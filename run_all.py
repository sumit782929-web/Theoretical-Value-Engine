import os, subprocess, sys
for d in ('data','clean','fo','output'): os.makedirs(d,exist_ok=True)
for s in ['build_prices','walkforward_engine','results_test','extract_fo','derivatives_engine']:
    print('\n>>>',s,flush=True); subprocess.run([sys.executable,s+'.py'],check=True)
