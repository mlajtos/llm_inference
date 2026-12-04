NB. ================================================================
NB. jpm fixture — Performance Monitor tracing for all test suites
NB. Include: load '.../tests/j/pm_fixture.ijs'
NB. Provides: pm_start (start tracing), pm_report (echo showtotal)
NB.
NB. On when LLM_PM is set in the environment (LLM_PM=1 run_all_tests.sh):
NB. it traces everything, model load and inference, to measure changes over
NB. time. Off otherwise: when its buffer (1e9 bytes) fills, J 9.8 beta dies
NB. without a word — two models loaded in one suite are enough.
NB.
NB. jpm lives in system (system/util/pm.ijs, locale 'jpm') but is NOT
NB. auto-loaded in a fresh console — the fixture loads it once per session.
NB. Console API: start_jpm_ <size>, showtotal_jpm_ '' (summary table),
NB. showdetail_jpm_ '' (per-line detail). The old GUI viewtotal_jpm_
NB. is gone since J9.7 (we run J9.8 — still absent).
NB. ================================================================
coclass 'inference'
PM_ON =: -. 0 -: 2!:5 'LLM_PM'

pm_start =: 3 : 0
  if. -. PM_ON do. '' return. end.
  load 'jpm'
  NB. Default SIZE = 1e9 on 64-bit (pm.ijs), the full-size buffer.
  start_jpm_ ''
  ''
)

pm_report =: 3 : 0
  if. -. PM_ON do. '' return. end.
  echo showtotal_jpm_ ''
  echo ''
  ''
)
