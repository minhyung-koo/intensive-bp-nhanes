"""Step 1: NHANES 원자료 다운로드 및 병합. 실행 전 검토용."""
from pathlib import Path
import pandas as pd
import requests

# 1. 저장 위치와 조사 기간 설정
# 현재 작업 폴더 아래 nhanes_data 폴더에 결과를 저장합니다.
OUT = Path('nhanes_data')
RAW = OUT / 'raw_xpt'
BASE = 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public'
CYCLES = [('2013-2014', 2013, 'H'), ('2015-2016', 2015, 'I'),
          ('2017-March2020', 2017, 'P')]

# 2. 연구에 필요한 모듈. 각 파일의 모든 원본 변수를 보존합니다.
MODULES = ['BPQ', 'DIQ', 'GHB', 'GLU', 'TCHOL', 'HDL', 'TRIGLY',
           'BIOPRO', 'ALB_CR', 'BMX', 'MCQ', 'SMQ', 'ALQ', 'KIQ_U',
           'HUQ', 'HIQ']


def read_xpt(year, name):
    """CDC XPT 다운로드. 이미 다운로드한 파일은 재사용합니다."""
    path = RAW / f'{year}_{name}.XPT'
    url = f'{BASE}/{year}/DataFiles/{name}.XPT'
    if not path.exists():
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        # 오류 페이지(HTML)가 XPT로 저장되는 것을 방지합니다.
        if not response.content.startswith(b'HEADER RECORD'):
            raise ValueError(f'XPT 형식이 아닙니다: {url}')
        path.write_bytes(response.content)
    try:
        df = pd.read_sas(path, format='xport', encoding='utf-8')
    except UnicodeDecodeError:
        # Older CDC files can contain Windows-1252 text.
        df = pd.read_sas(path, format='xport', encoding='cp1252')
    print(f'{name}: {len(df):,} rows')
    return df, url


def check_id(df, name, unique=True):
    """SEQN은 NHANES 개인 식별 번호입니다. 결측 및 중복을 검증합니다."""
    if 'SEQN' not in df or df['SEQN'].isna().any():
        raise ValueError(f'{name}: SEQN 누락')
    if unique and df['SEQN'].duplicated().any():
        raise ValueError(f'{name}: SEQN 중복. 병합 중단')


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    masters, medication_tables, audit = [], [], []

    # 3. 각 cycle을 독립적으로 병합합니다.
    for cycle, year, suffix in CYCLES:
        print(f'\n--- {cycle} ---')
        def filename(module):
            return f'P_{module}' if suffix == 'P' else f'{module}_{suffix}'

        # DEMO를 기준으로 전체 조사 대상자를 유지합니다.
        master, url = read_xpt(year, filename('DEMO'))
        check_id(master, 'DEMO')
        master['survey_cycle'] = cycle
        n = len(master)
        audit.append({'cycle': cycle, 'module': 'DEMO', 'url': url,
                      'source_rows': n, 'matched_people': n,
                      'master_rows': n, 'status': 'loaded'})

        # 마지막 cycle은 자동혈압계 BPXO 사용.
        modules = ['BPXO' if suffix == 'P' else 'BPX'] + MODULES
        if suffix != 'P':
            modules += ['PFQ', 'DLQ']
        else:
            # 2017-March 2020 통합 공개자료에 동일 모듈이 없음.
            for module in ['PFQ', 'DLQ']:
                audit.append({'cycle': cycle, 'module': module,
                              'master_rows': n, 'status': 'not available in pooled release'})

        for module in modules:
            df, url = read_xpt(year, filename(module))
            check_id(df, module)
            if not df['SEQN'].isin(master['SEQN']).all():
                raise ValueError(f'{module}: DEMO에 없는 SEQN 존재')
            matched = int(master['SEQN'].isin(df['SEQN']).sum())
            # 모듈명 접두어를 붙여 같은 이름의 원본 변수 충돌을 방지.
            # 예: GLU__WTSAF2YR, TRIGLY__WTSAF2YR
            df = df.rename(columns={c: f'{module}__{c}'
                                   for c in df.columns if c != 'SEQN'})
            # left join: 검사하지 않은 사람도 삭제하지 않습니다.
            master = master.merge(df, on='SEQN', how='left', validate='one_to_one')
            if len(master) != n:
                raise ValueError(f'{module}: 병합 후 행 수 변경')
            audit.append({'cycle': cycle, 'module': module, 'url': url,
                          'source_rows': len(df), 'matched_people': matched,
                          'master_rows': len(master), 'status': 'loaded'})

        # 4. 처방약은 한 사람이 여러 행을 가질 수 있으므로 별도 처리.
        rx, url = read_xpt(year, filename('RXQ_RX'))
        check_id(rx, 'RXQ_RX', unique=False)
        if not rx['SEQN'].isin(master['SEQN']).all():
            raise ValueError('RXQ_RX: DEMO에 없는 SEQN 존재')
        rx['survey_cycle'] = cycle
        medication_tables.append(rx)
        # 개인별 모든 처방약 기록을 JSON 문자열 하나로 묶습니다.
        # 원본의 약물 ID, 이름, 응답 코드, 복용 사유 등을 그대로 보존.
        records = rx.drop(columns='survey_cycle').groupby('SEQN', sort=False)
        rx_person = pd.DataFrame([
            {'SEQN': seqn, 'rx_records_json': group.drop(columns='SEQN').to_json(
                orient='records', force_ascii=False, double_precision=15)}
            for seqn, group in records
        ])
        master = master.merge(rx_person, on='SEQN', how='left', validate='one_to_one')
        if len(master) != n:
            raise ValueError('RXQ_RX 병합 후 행 수 변경')
        audit.append({'cycle': cycle, 'module': 'RXQ_RX', 'url': url,
                      'source_rows': len(rx), 'matched_people': len(rx_person),
                      'master_rows': len(master), 'status': 'loaded'})
        masters.append(master)

    # 5. 서로 다른 조사 기간의 데이터를 세로로 합칩니다.
    # 특정 cycle에만 존재하는 변수는 다른 cycle에서 결측으로 유지됩니다.
    result = pd.concat(masters, ignore_index=True, sort=False)
    if result.duplicated(['survey_cycle', 'SEQN']).any():
        raise ValueError('cycle + SEQN 중복')
    if result['SEQN'].duplicated().any():
        raise ValueError('cycle 간 SEQN 중복: 조사 기간 중복 여부 확인 필요')
    if len(result) != sum(map(len, masters)):
        raise ValueError('통합 후 행 수 불일치')

    # 6. 약물 분류 사전 다운로드. 개인 데이터가 아니므로 별도 보존합니다.
    drug, url = read_xpt(1988, 'RXQ_DRUG')
    audit.append({'cycle': '1988-2020', 'module': 'RXQ_DRUG', 'url': url,
                  'source_rows': len(drug), 'status': 'loaded'})

    # 7. 모든 필수 다운로드와 검증이 성공한 뒤 결과를 저장합니다.
    result.to_csv(OUT / 'nhanes_master.csv', index=False)
    pd.concat(medication_tables, ignore_index=True, sort=False).to_csv(
        OUT / 'nhanes_medications_raw.csv', index=False)
    drug.to_csv(OUT / 'nhanes_drug_dictionary.csv', index=False)
    pd.DataFrame(audit).to_csv(OUT / 'download_merge_log.csv', index=False)
    print('\nCycle별 원본 인원수:')
    print(result.groupby('survey_cycle').size())
    print(f'총 {len(result):,}명, {len(result.columns):,}개 열')
    print(f'저장 위치: {OUT.resolve()}')


# 이 파일을 직접 실행할 때에만 다운로드 및 병합을 시작합니다.
if __name__ == '__main__':
    main()
