import json
import pathlib
import subprocess
import sys
import yaml

WORKFLOW_PATH = '.github/workflows/release-matrix.yml'
PKG_PATH = 'sdk/ts/package.json'
BASELINE_REF = 'e789d6b'


def fail(message: str, code: int = 1) -> None:
    print(f'ERROR: {message}', file=sys.stderr)
    sys.exit(code)


def as_dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def as_list(value) -> list:
    return value if isinstance(value, list) else []


def main() -> None:
    if len(sys.argv) == 1:
        mode = 'current'
    elif len(sys.argv) == 2 and sys.argv[1] in ('baseline', 'current'):
        mode = sys.argv[1]
    else:
        fail('Usage: python .astra/audit.py [baseline|current]', code=2)

    try:
        raw_workflow = (
            subprocess.check_output(['git', 'show', f'{BASELINE_REF}:{WORKFLOW_PATH}'], stderr=subprocess.PIPE)
            if mode == 'baseline'
            else pathlib.Path(WORKFLOW_PATH).read_bytes()
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        fail(f'Failed to load {WORKFLOW_PATH} ({mode}): {exc}')

    try:
        workflow = yaml.safe_load(raw_workflow)
    except yaml.YAMLError as exc:
        fail(f'Failed to parse {WORKFLOW_PATH} as YAML: {exc}')

    if not isinstance(workflow, dict):
        fail(f'Unexpected YAML root in {WORKFLOW_PATH}: expected mapping')

    jobs = workflow.get('jobs')
    if not isinstance(jobs, dict):
        fail(f'Missing or invalid "jobs" mapping in {WORKFLOW_PATH}')

    def get_job(job_name: str) -> dict:
        return as_dict(jobs.get(job_name))

    def runs(job_name: str) -> str:
        steps = as_list(get_job(job_name).get('steps'))
        return '\n'.join(
            step['run']
            for step in steps
            if isinstance(step, dict) and isinstance(step.get('run'), str)
        )

    try:
        pkg = json.loads(pathlib.Path(PKG_PATH).read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail(f'Failed to load {PKG_PATH}: {exc}')

    if not isinstance(pkg, dict):
        fail(f'Unexpected JSON root in {PKG_PATH}: expected object')

    native_job = get_job('build-native')
    matrix_include = as_list(as_dict(as_dict(native_job.get('strategy')).get('matrix')).get('include'))
    native = runs('build-native')
    wasm_job = get_job('build-wasm')
    wasm = runs('build-wasm')
    sdk = runs('verify-ts-sdk')
    sdk_test_script = as_dict(pkg.get('scripts')).get('test')
    sdk_test_script = sdk_test_script if isinstance(sdk_test_script, str) else ''

    needs_raw = get_job('publish-release').get('needs')
    needs = needs_raw if isinstance(needs_raw, list) else []
    needs_set = {item for item in needs if isinstance(item, str)}

    scan_steps = as_list(get_job('scan-secrets').get('steps'))
    scan_first_with = as_dict(as_dict(scan_steps[0]).get('with')) if scan_steps else {}

    checks = {
        'linux': matrix_include == [
            {'os': 'ubuntu-latest', 'target': 'x86_64-unknown-linux-gnu'},
            {'os': 'ubuntu-24.04-arm', 'target': 'aarch64-unknown-linux-gnu'},
        ],
        'native': all(x in native for x in ['cargo test --workspace', 'cargo build --release --target']),
        'native-check-clippy': all(
            x in native for x in ['cargo check --workspace', 'cargo clippy --workspace --all-targets -- -D warnings']
        ),
        'wasm-build': 'cargo build --release --target wasm32-unknown-unknown' in wasm,
        'wasm-tests': (
            'cargo test -p axiom-core --target wasm32-unknown-unknown --tests' in wasm
            and 'CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER' in str(wasm_job)
        ),
        'sdk-tests': 'node --test' in sdk or ('npm test' in sdk and 'node --test' in sdk_test_script),
        'sdk-noEmit': 'tsc --noEmit' in sdk,
        'locked-installs': all('npm ci' in runs(j) for j in ['verify-ts-sdk', 'verify-parity']),
        'parity': 'node scripts/verify_parity.mjs' in runs('verify-parity'),
        'publish-dependencies': {'build-native', 'build-wasm', 'verify-ts-sdk', 'verify-parity'} <= needs_set,
        'secret-scan': (
            'scan-secrets' in needs_set
            and 'gitleaks' in runs('scan-secrets')
            and '--redact=100' in runs('scan-secrets')
            and scan_first_with.get('fetch-depth') == 0
        ),
    }

    print(json.dumps(checks, indent=2))
    sys.exit(int(not all(checks.values())))


if __name__ == '__main__':
    main()
