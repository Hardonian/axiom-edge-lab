import yaml,subprocess,pathlib,sys,json
path='.github/workflows/release-matrix.yml'
s=subprocess.check_output(['git','show','e789d6b:'+path]) if sys.argv[1]=='baseline' else pathlib.Path(path).read_bytes()
jobs=yaml.safe_load(s)['jobs']
def runs(job):
 return '\n'.join(x.get('run','') for x in jobs[job]['steps'])
native=runs('build-native')
wasm=runs('build-wasm')
sdk=runs('verify-ts-sdk')
pkg=json.loads(pathlib.Path('sdk/ts/package.json').read_text())
needs=jobs['publish-release']['needs']
checks={
'linux':jobs['build-native']['strategy']['matrix']['include']==[dict(os='ubuntu-latest',target='x86_64-unknown-linux-gnu'),dict(os='ubuntu-24.04-arm',target='aarch64-unknown-linux-gnu')],
'native':all(x in native for x in ['cargo test --workspace','cargo build --release --target']),
'native-check-clippy':all(x in native for x in ['cargo check --workspace','cargo clippy --workspace --all-targets -- -D warnings']),
'wasm-build':'cargo build --release --target wasm32-unknown-unknown' in wasm,
'wasm-tests':'cargo test -p axiom-core --target wasm32-unknown-unknown --tests' in wasm and 'CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER' in str(jobs['build-wasm']),
'sdk-tests':'node --test' in sdk or ('npm test' in sdk and 'node --test' in pkg['scripts']['test']),
'sdk-noEmit':'tsc --noEmit' in sdk,
'locked-installs':all('npm ci' in runs(j) for j in ['verify-ts-sdk','verify-parity']),
'parity':'node scripts/verify_parity.mjs' in runs('verify-parity'),
'publish-dependencies':set(['build-native','build-wasm','verify-ts-sdk','verify-parity'])<=set(needs),
'secret-scan':'scan-secrets' in needs and 'gitleaks' in runs('scan-secrets') and '--redact=100' in runs('scan-secrets') and jobs['scan-secrets']['steps'][0]['with']['fetch-depth']==0}
print(json.dumps(checks,indent=2))
sys.exit(int(not all(checks.values())))

