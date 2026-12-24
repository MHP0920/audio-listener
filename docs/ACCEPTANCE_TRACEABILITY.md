# Acceptance traceability — D1..D7 review fix plan

Base: `dfea0a72fbd108825df59656f8e92e4a45a0d5ff`; inherited candidate:
`158ad53dc04da0131da881c99e1ca9eb6b77ef9f` (audio-whisper subtree).
Verification host: Linux guest with `QT_QPA_PLATFORM=offscreen`; optional `df`
blocked, fake frozen CUDA directories and stub PyInstaller hook functions.
Windows 11, WASAPI loopback and real CUDA/GTX 1650 Ti loading are
**NOT_LIVE_VERIFIED** and listed in `docs/WINDOWS_MANUAL_CHECKLIST.md`.

Each row maps a criterion ID to the implementation lines and the automated
test node(s) that prove it.  The bound-check module is
`tests/test_d1_d7_review_checks.py`.

## Controller check bindings

Report these checks in job checks with `covers`:

- `review_traceability_checks` — command:
  `QT_QPA_PLATFORM=offscreen python3 -m pytest -q tests/test_d1_d7_review_checks.py -k ac_review_traceability`
  — covers `["ac_review_traceability"]`.  It runs the real documentation,
  file/line citation, forbidden-claim, manual-checklist and
  hard-coded-data/bundled-weight assertions, plus the mutation self-check.
- `d1_d7_review_checks` — command:
  `QT_QPA_PLATFORM=offscreen python3 -m pytest -q tests/test_d1_d7_review_checks.py`
  — covers all 18 previously unbound criteria in the table below (including
  `ac_review_traceability`) alongside the existing `full_suite`,
  `frozen_hashes`, `d1_d2_tests`, `d3_d4_tests`, `d5_d6_tests`, `d7_test`
  and `gui_visual_capture` checks.

```json
{
  "review_traceability_checks": ["ac_review_traceability"],
  "d1_d7_review_checks": [
    "ac_review_traceability",
    "ac_d1_worker_errors",
    "ac_d2_denoise_availability",
    "ac_d3_gpu_libs",
    "ac_d4_packaging",
    "ac_d5_partial_display",
    "ac_d6_lag_diagnosis",
    "ac_d7_posix_guard",
    "ac_global_suite_and_frozen",
    "chk_D1_1",
    "chk_D1_2",
    "chk_D1_3",
    "chk_D1_4",
    "chk_D2_1",
    "chk_D2_2",
    "chk_D2_3",
    "chk_D2_4",
    "chk_D3_1",
    "chk_D3_2",
    "chk_D3_3",
    "chk_D3_4",
    "chk_D4_1",
    "chk_D4_2",
    "chk_D4_3",
    "chk_D4_4",
    "chk_D5_1",
    "chk_D5_2",
    "chk_D5_3",
    "chk_D5_4",
    "chk_D5_5",
    "chk_D6_1",
    "chk_D6_2",
    "chk_D6_3",
    "chk_D7_1",
    "chk_global_1",
    "chk_global_2",
    "chk_global_3",
    "chk_global_4"
  ]
}
```

| Criterion | What is proven | Implementation (file:line) | Tests (node ids) |
|---|---|---|---|
| `ac_global_suite_and_frozen` | Full offscreen suite, frozen hashes, matcher unchanged, no Mission F recall/FP regression | `eval/mission_f/check_frozen.py:47`, `eval/mission_f/frozen_hashes.json:54`, `eval/mission_f/results/baseline_and_final.json:1` | `tests/test_d1_d7_review_checks.py::test_chk_global_2_matcher_and_frozen_hashes_gate`, `tests/test_d1_d7_review_checks.py::test_chk_global_3_check_frozen_pass`, `tests/test_d1_d7_review_checks.py::test_chk_global_4_mission_f_no_recall_fp_regression` |
| `chk_global_1` | Full suite runs with offscreen Qt configuration | `tests/conftest.py:14`, `docs/MISSION_REPORT.md:48` | `tests/test_d1_d7_review_checks.py::test_chk_global_1_offscreen_pytest_configuration` |
| `chk_global_2` | `matcher.py` bytes/scoring/defaults unchanged against frozen manifest | `audio_whisper/matcher.py:34`, `audio_whisper/matcher.py:942`, `eval/mission_f/frozen_hashes.json:75` | `tests/test_d1_d7_review_checks.py::test_chk_global_2_matcher_and_frozen_hashes_gate`, `tests/test_matcher.py::test_default_threshold_is_eighty_percent` |
| `chk_global_3` | `python eval/mission_f/check_frozen.py` passes with no missing/extra/modified files | `eval/mission_f/check_frozen.py:47`, `eval/mission_f/frozen_hashes.json:54` | `tests/test_d1_d7_review_checks.py::test_chk_global_3_check_frozen_pass` |
| `chk_global_4` | Mission F final FP/FP-per-hour not worse, recall/precision not lower, rule met on dev+held-out | `eval/mission_f/results/baseline_and_final.json:1`, `eval/mission_f/REPORT.md:1` | `tests/test_d1_d7_review_checks.py::test_chk_global_4_mission_f_no_recall_fp_regression`, `tests/test_mission_f_traceability.py::test_facts_job0_plan_changes_match_final_config_and_results` |
| `ac_d1_worker_errors` | Permanent errors stop worker/report once; transient errors stay non-blocking; Start/Stop match real worker; offscreen fake worker test | `audio_whisper/gui.py:620`, `audio_whisper/gui.py:3043`, `audio_whisper/app.py:137` | `tests/test_d1_worker_errors.py::test_permanent_chunk_error_stops_worker_and_reports_once`, `tests/test_d1_worker_errors.py::test_transient_chunk_error_keeps_ui_listening_and_non_blocking`, `tests/test_d1_worker_errors.py::test_start_stop_track_real_worker_and_h1_race`, `tests/test_d1_worker_errors.py::test_continuous_failing_chunks_show_at_most_one_dialog_and_stop_works`, `tests/test_d1_d7_review_checks.py::test_chk_D1_1_permanent_error_stops_worker_and_reports_once` |
| `chk_D1_1` | Permanent error (missing library/missing DLL) stops worker, reports once, UI consistent | `audio_whisper/gui.py:192`, `audio_whisper/gui.py:620`, `audio_whisper/gui.py:3043`, `audio_whisper/app.py:137` | `tests/test_d1_worker_errors.py::test_permanent_chunk_error_stops_worker_and_reports_once`, `tests/test_d1_worker_errors.py::test_permanent_chunk_error_stops_worker_once_and_keeps_start_locked_until_finished`, `tests/test_d1_d7_review_checks.py::test_chk_D1_1_permanent_error_stops_worker_and_reports_once` |
| `chk_D1_2` | Transient chunk error keeps LISTENING, shows status + `[ERROR]` transcript, never dialogs | `audio_whisper/gui.py:3043`, `audio_whisper/gui.py:3049`, `audio_whisper/gui.py:3052`, `audio_whisper/app.py:140` | `tests/test_d1_worker_errors.py::test_transient_chunk_error_keeps_worker_running`, `tests/test_d1_worker_errors.py::test_transient_chunk_error_keeps_ui_listening_and_non_blocking`, `tests/test_d1_d7_review_checks.py::test_chk_D1_2_transient_error_keeps_listening_non_blocking` |
| `chk_D1_3` | Start/Stop derive from real worker; no second session while old worker runs; stale signals ignored | `audio_whisper/gui.py:2777`, `audio_whisper/gui.py:2790`, `audio_whisper/gui.py:2808`, `audio_whisper/gui.py:2895`, `audio_whisper/gui.py:2908`, `audio_whisper/app.py:105` | `tests/test_d1_worker_errors.py::test_start_stop_track_real_worker_and_h1_race`, `tests/test_d1_d7_review_checks.py::test_chk_D1_3_start_stop_match_real_worker_no_second_session` |
| `chk_D1_4` | Offscreen continuously failing fake QThread yields at most one dialog and usable Stop | `audio_whisper/gui.py:3043`, `audio_whisper/gui.py:2790` | `tests/test_d1_worker_errors.py::test_continuous_failing_chunks_show_at_most_one_dialog_and_stop_works` |
| `ac_d2_denoise_availability` | Startup `df` probe disables control with install hint; no chunk sent without `df`; saved denoise=on auto-off reported once; blocked-import test | `audio_whisper/denoise.py:59`, `audio_whisper/gui.py:1911`, `audio_whisper/gui.py:1939`, `audio_whisper/gui.py:595` | `tests/test_d2_denoise_availability.py::test_denoise_available_probe_sees_blocked_df`, `tests/test_d2_denoise_availability.py::test_gui_disables_denoise_checkbox_with_install_hint_when_df_missing`, `tests/test_d2_denoise_availability.py::test_worker_never_sends_chunk_to_denoiser_without_df`, `tests/test_d2_denoise_availability.py::test_saved_denoise_on_is_auto_disabled_and_reported_once`, `tests/test_d1_d7_review_checks.py::test_chk_D2_1_startup_probes_df_and_disables_control_with_hint` |
| `chk_D2_1` | Startup probes importable `df`; absent -> checkbox disabled + install hint with torch/optional note | `audio_whisper/denoise.py:59`, `audio_whisper/gui.py:1911`, `audio_whisper/gui.py:1919`, `audio_whisper/gui.py:1924`, `audio_whisper/gui.py:1086` | `tests/test_d2_denoise_availability.py::test_denoise_available_probe_sees_blocked_df`, `tests/test_d2_denoise_availability.py::test_gui_disables_denoise_checkbox_with_install_hint_when_df_missing`, `tests/test_d1_d7_review_checks.py::test_chk_D2_1_startup_probes_df_and_disables_control_with_hint` |
| `chk_D2_2` | Chunks never reach denoiser when `df` is missing; raw audio transcribed; worker auto-off once | `audio_whisper/denoise.py:38`, `audio_whisper/gui.py:595`, `audio_whisper/gui.py:605` | `tests/test_d2_denoise_availability.py::test_apply_denoise_skips_without_df`, `tests/test_d2_denoise_availability.py::test_worker_never_sends_chunk_to_denoiser_without_df`, `tests/test_d1_d7_review_checks.py::test_chk_D2_2_chunks_never_reach_denoiser_without_df` |
| `chk_D2_3` | Saved `denoise=on` without `df` turns OFF and reports once in status | `audio_whisper/gui.py:1901`, `audio_whisper/gui.py:1939`, `audio_whisper/gui.py:1088` | `tests/test_d2_denoise_availability.py::test_saved_denoise_on_is_auto_disabled_and_reported_once`, `tests/test_d1_d7_review_checks.py::test_chk_D2_3_saved_denoise_on_auto_disabled_reported_once` |
| `chk_D2_4` | Tests deterministically block `import df` via `sys.modules['df'] = None` | `audio_whisper/denoise.py:62` | `tests/test_d2_denoise_availability.py::test_denoise_available_probe_sees_blocked_df`, `tests/test_d2_denoise_availability.py::test_apply_denoise_skips_without_df`, `tests/test_d2_denoise_availability.py::test_saved_denoise_on_is_auto_disabled_and_reported_once`, `tests/test_d1_d7_review_checks.py::test_chk_D2_2_chunks_never_reach_denoiser_without_df` |
| `ac_d3_gpu_libs` | Optional GPU build/requirements; frozen-aware DLL discovery; clear missing-DLL error; one CPU fallback offer; GPU load NOT_LIVE_VERIFIED | `audio_whisper/gpu_setup.py:489`, `audio_whisper/gpu_setup.py:562`, `audio_whisper/gpu_setup.py:864`, `packaging/standalone/audio-whisper.spec:43`, `packaging/standalone/build_windows.ps1:20`, `audio_whisper/app.py:145` | `tests/test_d3_gpu_libs.py::test_discover_frozen_windows_dlls_beside_exe_and_meipass`, `tests/test_d3_gpu_libs.py::test_missing_dll_error_names_searched_dirs_and_remedies`, `tests/test_d3_gpu_libs.py::test_gui_offers_cpu_fallback_once_for_missing_dll`, `tests/test_d3_gpu_libs.py::test_spec_and_ps1_support_optional_gpu_build`, `tests/test_d1_d7_review_checks.py::test_chk_D3_1_spec_and_ps1_optional_gpu_build_behavior` |
| `chk_D3_1` | Specs bundle `nvidia.cublas`/`cudnn`/`cuda_nvrtc` with `collect_dynamic_libs(..., destdir='.')` when GPU on; ps1 `-Gpu`/env installs `requirements-gpu.txt` only when enabled | `packaging/standalone/audio-whisper.spec:21`, `packaging/standalone/audio-whisper.spec:43`, `packaging/standalone/audio-whisper.spec:47`, `packaging/windows/audio-whisper.spec:20`, `packaging/windows/audio-whisper.spec:45`, `packaging/standalone/build_windows.ps1:5`, `packaging/standalone/build_windows.ps1:12`, `packaging/standalone/build_windows.ps1:20`, `packaging/standalone/build_windows.ps1:21` | `tests/test_d3_gpu_libs.py::test_spec_and_ps1_support_optional_gpu_build`, `tests/test_d1_d7_review_checks.py::test_chk_D3_1_spec_and_ps1_optional_gpu_build_behavior` |
| `chk_D3_2` | Frozen `discover_nvidia_libs` finds DLLs beside exe, `_internal`, `sys._MEIPASS` in fake dirs (Windows and Linux patterns) | `audio_whisper/gpu_setup.py:489`, `audio_whisper/gpu_setup.py:496`, `audio_whisper/gpu_setup.py:500`, `audio_whisper/gpu_setup.py:503`, `audio_whisper/gpu_setup.py:562`, `audio_whisper/gpu_setup.py:598` | `tests/test_d3_gpu_libs.py::test_discover_frozen_windows_dlls_beside_exe_and_meipass`, `tests/test_d3_gpu_libs.py::test_discover_frozen_linux_shared_objects_beside_exe` |
| `chk_D3_3` | Missing-DLL error/report names every searched directory and remedies (`requirements-gpu.txt`, GPU build option, CPU) | `audio_whisper/gpu_setup.py:864`, `audio_whisper/gpu_setup.py:881`, `audio_whisper/gpu_setup.py:894`, `audio_whisper/gpu_setup.py:562`, `audio_whisper/gpu_setup.py:623` | `tests/test_d3_gpu_libs.py::test_missing_dll_error_names_searched_dirs_and_remedies`, `tests/test_d1_d7_review_checks.py::test_chk_D3_3_missing_dll_error_lists_searched_dirs_and_remedy` |
| `chk_D3_4` | Missing CUDA DLL offers CPU/int8 switch once, stops worker, does not repeat per chunk; GPU load labelled NOT_LIVE_VERIFIED | `audio_whisper/gui.py:227`, `audio_whisper/gui.py:3071`, `audio_whisper/gui.py:3072`, `audio_whisper/app.py:137`, `audio_whisper/app.py:145`, `audio_whisper/app.py:161`, `docs/WINDOWS_MANUAL_CHECKLIST.md:71` | `tests/test_d3_gpu_libs.py::test_gui_offers_cpu_fallback_once_for_missing_dll`, `tests/test_d1_d7_review_checks.py::test_chk_D3_4_gui_offers_cpu_fallback_once_no_chunk_repeat` |
| `ac_d4_packaging` | Shared hidden imports, Start-Process smoke exit code, console option, BUILD.md cmd commands | `packaging/hidden_imports.py:9`, `packaging/standalone/audio-whisper.spec:53`, `packaging/windows/audio-whisper.spec:33`, `packaging/standalone/build_windows.ps1:33`, `packaging/standalone/BUILD.md:18` | `tests/test_d4_packaging.py::test_both_specs_load_one_shared_hidden_imports_list`, `tests/test_d4_packaging.py::test_specs_support_console_option`, `tests/test_d4_packaging.py::test_build_windows_ps1_uses_start_process_wait_passthru_exitcode`, `tests/test_d4_packaging.py::test_build_md_documents_cmd_commands`, `tests/test_d1_d7_review_checks.py::test_chk_D4_3_console_option_specs_and_script` |
| `chk_D4_1` | Both specs load one shared hidden-imports list including Windows backends and compare equal | `packaging/hidden_imports.py:9`, `packaging/hidden_imports.py:27`, `packaging/hidden_imports.py:28`, `packaging/hidden_imports.py:29`, `packaging/hidden_imports.py:30`, `packaging/standalone/audio-whisper.spec:20`, `packaging/standalone/audio-whisper.spec:53`, `packaging/windows/audio-whisper.spec:19`, `packaging/windows/audio-whisper.spec:33` | `tests/test_d4_packaging.py::test_both_specs_load_one_shared_hidden_imports_list` |
| `chk_D4_2` | `build_windows.ps1` runs `Start-Process -Wait -PassThru` and fails on non-zero `ExitCode` | `packaging/standalone/build_windows.ps1:33`, `packaging/standalone/build_windows.ps1:34`, `packaging/standalone/build_windows.ps1:36` | `tests/test_d4_packaging.py::test_build_windows_ps1_uses_start_process_wait_passthru_exitcode` |
| `chk_D4_3` | Both specs emit `console=True` when `AUDIO_WHISPER_CONSOLE=1` and `False` otherwise; ps1 `-Console` maps to env | `packaging/standalone/audio-whisper.spec:27`, `packaging/standalone/audio-whisper.spec:74`, `packaging/windows/audio-whisper.spec:26`, `packaging/windows/audio-whisper.spec:74`, `packaging/standalone/build_windows.ps1:7`, `packaging/standalone/build_windows.ps1:13`, `packaging/standalone/build_windows.ps1:15` | `tests/test_d4_packaging.py::test_specs_support_console_option`, `tests/test_d1_d7_review_checks.py::test_chk_D4_3_console_option_specs_and_script` |
| `chk_D4_4` | `BUILD.md` documents concrete `cmd.exe` commands for CPU, `-Console`, GPU, `-Gpu` and smoke log | `packaging/standalone/BUILD.md:18`, `packaging/standalone/BUILD.md:21`, `packaging/standalone/BUILD.md:24`, `packaging/standalone/BUILD.md:29`, `packaging/standalone/BUILD.md:46`, `packaging/standalone/BUILD.md:79` | `tests/test_d4_packaging.py::test_build_md_documents_cmd_commands` |
| `ac_d5_partial_display` | Matches table shows partial/full kind and matched/total syllables, no whole-keyword 100% for partial, tooltip explains partial=N, matcher untouched, offscreen GUI test | `audio_whisper/gui.py:3612`, `audio_whisper/gui.py:3636`, `audio_whisper/gui.py:3663`, `audio_whisper/gui.py:1134` | `tests/test_d5_partial_display.py::test_keyword_tooltip_explains_partial_n_syllables`, `tests/test_d5_partial_display.py::test_partial_match_row_shows_partial_2_of_7_not_whole_100_percent`, `tests/test_d5_partial_display.py::test_full_match_row_shows_full_and_total_syllables`, `tests/test_d1_d7_review_checks.py::test_chk_D5_1_table_partial_kind_syllables_no_100`, `tests/test_d1_d7_review_checks.py::test_chk_D5_4_offscreen_gui_partial_display` |
| `chk_D5_1` | Table shows match kind `partial 2/7` and `full 2/2` | `audio_whisper/gui.py:3612`, `audio_whisper/gui.py:3625`, `audio_whisper/gui.py:3629`, `audio_whisper/gui.py:3632`, `audio_whisper/gui.py:3663`, `audio_whisper/gui.py:3682` | `tests/test_d5_partial_display.py::test_partial_match_row_shows_partial_2_of_7_not_whole_100_percent`, `tests/test_d5_partial_display.py::test_full_match_row_shows_full_and_total_syllables`, `tests/test_d1_d7_review_checks.py::test_chk_D5_1_table_partial_kind_syllables_no_100` |
| `chk_D5_2` | Matched syllables column shows `2/7` (and `2/2` full) | `audio_whisper/gui.py:3624`, `audio_whisper/gui.py:3627`, `audio_whisper/gui.py:3633`, `audio_whisper/gui.py:3692` | `tests/test_d5_partial_display.py::test_partial_match_row_shows_partial_2_of_7_not_whole_100_percent`, `tests/test_d5_partial_display.py::test_full_match_row_shows_full_and_total_syllables`, `tests/test_d1_d7_review_checks.py::test_chk_D5_1_table_partial_kind_syllables_no_100` |
| `chk_D5_3` | Partial fragment never rendered as 100% similarity of whole keyword | `audio_whisper/gui.py:3636`, `audio_whisper/gui.py:3637`, `audio_whisper/gui.py:3638`, `audio_whisper/gui.py:3673` | `tests/test_d5_partial_display.py::test_partial_match_row_shows_partial_2_of_7_not_whole_100_percent`, `tests/test_d1_d7_review_checks.py::test_chk_D5_1_table_partial_kind_syllables_no_100` |
| `chk_D5_4` | Keyword tooltip explains `partial=N` (N adjacent syllables, partial=0 disables); offscreen GUI test | `audio_whisper/gui.py:1134`, `audio_whisper/gui.py:1138`, `audio_whisper/gui.py:1139` | `tests/test_d5_partial_display.py::test_keyword_tooltip_explains_partial_n_syllables`, `tests/test_d1_d7_review_checks.py::test_chk_D5_2_tooltip_partial_n_and_matcher_defaults_unchanged`, `tests/test_d1_d7_review_checks.py::test_chk_D5_4_offscreen_gui_partial_display` |
| `chk_D5_5` | Matcher scoring/defaults unchanged (frozen sha256 + default threshold 0.80) | `audio_whisper/matcher.py:34`, `audio_whisper/matcher.py:942`, `eval/mission_f/frozen_hashes.json:75` | `tests/test_matcher.py::test_default_threshold_is_eighty_percent`, `tests/test_d1_d7_review_checks.py::test_chk_D5_2_tooltip_partial_n_and_matcher_defaults_unchanged`, `tests/test_d1_d7_review_checks.py::test_chk_global_2_matcher_and_frozen_hashes_gate` |
| `ac_d6_lag_diagnosis` | Harness measures transcribe/match/runtime-cascade/evidence on tests/assets audio partial=0 vs 4; numbers/root cause documented; behind message context | `tools/lag_harness.py:75`, `tools/lag_harness.py:125`, `tools/lag_harness.py:157`, `audio_whisper/gui.py:3453`, `docs/MISSION_REPORT.md:124` | `tests/test_d6_lag_diagnosis.py::test_running_behind_message_includes_device_model_compute_and_sources`, `tests/test_d6_lag_diagnosis.py::test_lag_harness_measures_stages_partial_zero_vs_four`, `tests/test_d1_d7_review_checks.py::test_chk_D6_3_behind_message_has_device_model_compute_sources` |
| `chk_D6_1` | Harness runs 30 iterations for partial 0 and 4 on tests/assets/sample_en.wav with all 4 stages median/p95 and match/cascade counts | `tools/lag_harness.py:42`, `tools/lag_harness.py:75`, `tools/lag_harness.py:125`, `tools/lag_harness.py:131`, `tools/lag_harness.py:136`, `tools/lag_harness.py:146`, `tools/lag_harness.py:157` | `tests/test_d6_lag_diagnosis.py::test_lag_harness_measures_stages_partial_zero_vs_four` |
| `chk_D6_2` | Root cause stated with measured numbers (match 0.863->8.101 ms; cascade 2.129->27.387 ms; 2x matches/calls) as algorithmic load, no guess-fix | `docs/MISSION_REPORT.md:145`, `docs/MISSION_REPORT.md:152`, `tools/lag_harness.py:36` | `tests/test_d6_lag_diagnosis.py::test_lag_harness_measures_stages_partial_zero_vs_four` |
| `chk_D6_3` | Running-behind message includes device, model, compute type and source count (loopback 1, with mic 2) dynamically | `audio_whisper/gui.py:3453`, `audio_whisper/gui.py:3465`, `audio_whisper/gui.py:3467`, `audio_whisper/gui.py:3468`, `audio_whisper/capture_pipeline.py:687` | `tests/test_d6_lag_diagnosis.py::test_running_behind_message_includes_device_model_compute_and_sources`, `tests/test_d1_d7_review_checks.py::test_chk_D6_3_behind_message_has_device_model_compute_sources` |
| `ac_d7_posix_guard` | Package plus eval/mission_e and eval/mission_f modules import with resource/fcntl/pwd/grp/termios blocked; mutation self-check kills top-level `import resource` | `audio_whisper/cascade.py:11`, `audio_whisper/diagnose.py:17`, `eval/mission_e/run_eval.py:18` | `tests/test_d7_no_posix_only_imports.py::test_all_modules_import_with_posix_only_modules_blocked`, `tests/test_d7_no_posix_only_imports.py::test_mutation_self_check_rejects_top_level_resource_import` |
| `chk_D7_1` | Every audio_whisper and eval mission module imports with the five POSIX modules blocked in a subprocess | `audio_whisper/cascade.py:11`, `audio_whisper/diagnose.py:17`, `eval/mission_e/run_eval.py:18` | `tests/test_d7_no_posix_only_imports.py::test_all_modules_import_with_posix_only_modules_blocked` |
| `ac_review_traceability` | Every criterion has resolvable file:line and test node; no affirmative live Windows/GPU verification claim; checklist covers build/exe opens/GPU load/denoise lock/Stop after error; no hard-coded test data or bundled weights; mutation self-check rejects broken rows/claims/checklist/data | `docs/ACCEPTANCE_TRACEABILITY.md:1`, `docs/ACCEPTANCE_TRACEABILITY.md:15`, `docs/WINDOWS_MANUAL_CHECKLIST.md:1`, `docs/WINDOWS_MANUAL_CHECKLIST.md:8` | `tests/test_d1_d7_review_checks.py::test_ac_review_traceability_docs_checks_claims_checklist_no_hardcoded`, `tests/test_d1_d7_review_checks.py::test_ac_review_traceability_mutation_self_check` |
