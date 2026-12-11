# Sealed timestamp — TCGA-BRCA ER plan

Session names replaced with role placeholders on 18 Nov 2026; content otherwise unchanged; earlier versions are in the history.

The TCGA-BRCA confirmatory study (ER status) is developed on a separate branch, `tcga`. So that its plan can be shown
to precede its results whatever that branch's visibility, the SHA-256 of the locked plan and of the design files it
fixes is recorded here, on the main branch.

| File (on branch `tcga`) | Commit | Committed | SHA-256 of the file at that commit |
|---|---|---|---|
| `docs/tcga/plan.md` (the locked plan) | `e5ea567603251bb28a2ec732f187cc45a0bca7af` | 2026-11-06T20:43:38-05:00 | `e0019b37ae4c818ab03e40ffcbd8a3811332c8b1a08d7a34dfd35d5ed163337d` |
| `data/tcga_brca/design_er/patients.csv` (each patient's site, pool and role; no label) | `e5ea567603251bb28a2ec732f187cc45a0bca7af` | 2026-11-06T20:43:38-05:00 | `770c3f41ee828ccd39184c8428a5bfd7d154d1daee3ca09ecbb503be5b5c45f9` |
| `data/tcga_brca/design_er/pools.csv` (site → held-out pool) | `e5ea567603251bb28a2ec732f187cc45a0bca7af` | 2026-11-06T20:43:38-05:00 | `784262e0f44004cfb97929104691dcda4160463bf49dff18a06ea69792409616` |
| `data/tcga_brca/design_er/halvings.csv` (the halvings of the in-domain role) | `e5ea567603251bb28a2ec732f187cc45a0bca7af` | 2026-11-06T20:43:38-05:00 | `b5cd41daa9c23a18628123f856ae9361f4de5deb8070d5237eae479db4f50f16` |

Check: `git show <commit>:<path> | sha256sum`. GitHub recorded the push of that commit at 2026-11-07T01:43:39Z. The
design files rebuild byte for byte from `scripts/tcga_design.py` and the label and header tables committed at that
commit. Before the lock, no calibration-role, in-domain or held-out-pool patient had been scored, no pool had been
scored as held out, and no monitor had been run on TCGA; the plan's status paragraph lists what was done. Changes after
the lock are numbered deviations in `docs/tcga/deviations.md` on the same branch, and each is sealed here when it is made.

## OSF registration (added 7 Nov 2026)

The locked plan is registered on OSF as a Secondary Data Preregistration: **https://osf.io/mz3ph**, registered on
7 Nov 2026 (10:01 as OSF displays it) and pending OSF's 48-hour approval when this entry was written. It is embargoed
until 2028-05-07 at the latest and opens earlier, with the results paper. OSF keeps the uploaded files in an
associated project, https://osf.io/a45gx. The five attached files:

| Attached file | SHA-256 |
|---|---|
| `plan.md` (the locked plan, identical to `docs/tcga/plan.md` above) | `e0019b37ae4c818ab03e40ffcbd8a3811332c8b1a08d7a34dfd35d5ed163337d` |
| `plan.pdf` (a rendering of `plan.md`) | `4d3ef77277b997fd119c1aa214fa0cd3f5a841ed6e80ad7d49516e06e6c28de9` |
| `seal.txt` (the upload set's seal record) | `9d1e27bd3218f766f265efd36392f9a9945f29232220205a57c053c1fd464efe` |
| `design_files.zip` (`design_pools.csv`, `design_patients.csv`, `design_halvings.csv`) | `fcdfebc90ad72f6afe40cf1e5d516c0f8df8651686215e3ebf3585e4d4a7dffd` |
| `slides_and_doses.zip` (`manifest_dx.csv`, `doses.txt`) | `47a03c6874f8a822d5e52a7d5a378a1bada4974ca4e978f5f03d6b29fffc213d` |

OSF allowed five files, so the design files and the slide and dose lists were attached as two archives. Each archive
was extracted on 7 Nov: the three design files are byte-identical to the files sealed above, and every member of both
archives matches the SHA-256 listed in `seal.txt` (`manifest_dx.csv` is `data/tcga_brca/manifest_dx.csv` at the lock
commit, the slide file list; `doses.txt` lists the 17 doses with their committed strengths).

## Deviations and clarifications (on branch `tcga`)

| Entry | File | Commit | Committed | SHA-256 of the file at that commit |
|---|---|---|---|---|
| D1, a clarification: the batch design, fixed before any monitor run, and before any model was trained on the study's roles | `docs/tcga/deviations.md` | `21984c111b35896f5124e0789d8694b3ab48c2a2` | 2026-11-07T10:18:35-05:00 | `26bd224e551a8c64953cfe1db4da58e3a356430a5f507d5553a4ee5b7797181a` |
| D1 and D2, a clarification: the stream design, fixed before any stream run, and before any model was trained on the study's roles | `docs/tcga/deviations.md` | `990fe878cd24ea5b84e9618a037d9c20fb6de876` | 2026-11-07T10:41:00-05:00 | `3a7b6ffc0b96ac466a502bd83ddd5e6af88876594cbe95da42b02ee53ce73539` |
| D1 to D3, a clarification: the common operating point, H3's display, per-site readings, the permutation unit, refusals and the wsidrift pin, fixed before any monitor run and before any model was trained on the study's roles | `docs/tcga/deviations.md` | `dde788a3514e6c71447ececfac65871218ced693` | 2026-11-07T10:58:21-05:00 | `710ffcacb20c9e471bc87ae4412d2c5e04822c1363c79d617bed6d4bab48d24b` |
| D1 to D4, a clarification: the definitions behind the descriptive readings and the A4 report, fixed before any monitor run and before any model was trained on the study's roles | `docs/tcga/deviations.md` | `bed648047c6f235609e741b8557b0e54472af437` | 2026-11-07T11:13:52-05:00 | `62cfee731d856ed10d598598bd56cecf6932096cf4e535b7a4d1bd38d8d7620e` |
| D1 to D5, a clarification: the open choices in the readings beside the hypotheses (with the same-slide control's weighting named as a departure from the rehearsal's arithmetic), fixed before any monitor run and before any model was trained on the study's roles | `docs/tcga/deviations.md` | `77113ddcb04ed0e6bb8067760f3e8ffb14c4018a` | 2026-11-07T12:06:23-05:00 | `eedc93e7f093822aae5f454026e08811f339a24fc9eb5b869375a29ed395618a` |
| D1 to D6, a clarification: Tier 1a moved to just after training and before any reading, and the rules for any change after the first ER result, fixed while the models were training and before any model was graded | `docs/tcga/deviations.md` | `b43f4fb3b26b9135d7a0739e4c15010d53d2bc34` | 2026-11-07T18:38:07-05:00 | `1e77819d840f479d8cab5f0d58c6d29c2f8dafc1071044e0475261a93a18dd52` |
| D1 to D7, **after a result** (the gate count, 2026-11-08 02:25:54): each arm's run staged so its evaluability read is checked before any H1 output is opened, display only | `docs/tcga/deviations.md` | `333c01c054157a8dba980a465e914e930bf98a15` | 2026-11-08T02:33:15-05:00 | `bbca4c4eaf426d472267eaff8ea6fcaaa09a1ad4962dbe7deaefb54e09a2f2ad` |
| The run's record (D7): the seven operational scripts' last-modified times and SHA-256, the scripts committed unedited beside it | `docs/tcga/run/README.md` | `333c01c054157a8dba980a465e914e930bf98a15` | 2026-11-08T02:33:15-05:00 | `f56dc47b8a8e70f6c79eb9c717959d895c4446c8d34b37a676b447b4a07d41a1` |
| D1 to D8, **after a result**: each arm's dose scoring limited to that arm's own runs, with a completeness check by slide id after scoring | `docs/tcga/deviations.md` | `8fb30e985a5fabd3c08d9b6bdabfc3c894c67ce8` | 2026-11-09T05:36:52-05:00 | `e2aa56dd5f5eda78e4d595bc7eda950814fc2b960449fe9c98c884382353979e` |
| The run's record (D8): er_back.sh changed, score_check.py added | `docs/tcga/run/README.md` | `8fb30e985a5fabd3c08d9b6bdabfc3c894c67ce8` | 2026-11-09T05:36:52-05:00 | `f0aa591b7a833775174844751546bc3ee933153469a265f59a30f739554db1e6` |
| D1 to D9, **after a result**, descriptive only: the exactly paired view of doses that QC empties in part, and the removed slides' ER and type mix | `docs/tcga/deviations.md` | `c01afdd604ec38e6cff2f1f8b23f4199e8d7b289` | 2026-11-09T06:04:24-05:00 | `414f236c0fbec45c087828ff0ad9272bc0e9a121b18b036597638dfcba480792` |
| The run's record (D9): er_back.sh's readings stage calls the paired view | `docs/tcga/run/README.md` | `c01afdd604ec38e6cff2f1f8b23f4199e8d7b289` | 2026-11-09T06:04:24-05:00 | `476fe2b76bbc9661d501fdc36deac08a991eada5a9f2df90d6bb0bdc6e7482f3` |
| D1 to D10, **after a result**: the A3 stage checks that doses caught by QC in full have no graded rows | `docs/tcga/deviations.md` | `537adc94f3dffbb7ebb51ddf073f94fab6f2e77e` | 2026-11-09T06:07:16-05:00 | `176c67f86e9f7d8e39dd286326a4bbb48fcea1d311ff1dcaf4d4fc8f33cfb247` |
| The run's record (D10): a3_summary.py changed | `docs/tcga/run/README.md` | `537adc94f3dffbb7ebb51ddf073f94fab6f2e77e` | 2026-11-09T06:07:16-05:00 | `4c9c9e6c2b596b04b5910e4b590f2dd8bd5a18ad2e5d16a16306c62f395f5b67` |
| D1 to D11, **after a result**: the run wrapper's false failure on a silent step, fixed; the arm resumed at grading | `docs/tcga/deviations.md` | `fe569134399f2fe117d739c3d0634ab5b68b5fef` | 2026-11-09T08:38:49-05:00 | `01455bac135473f0ac54627df769d4a344eb09fb6c08707b59742059d1f1bab5` |
| The run's record (D11): er_back.sh changed; the wrapper as fixed and as it ran | `docs/tcga/run/README.md` | `fe569134399f2fe117d739c3d0634ab5b68b5fef` | 2026-11-09T08:38:49-05:00 | `2c61b1b42ab6b2b81c37a9190f8a58caf2fa6eab1eca2661e8c9e730d392b895` |
| D11's rerun check: the first grading's file hashes, taken before the rerun | `docs/tcga/run/d11_rerun_check.txt` | `fe569134399f2fe117d739c3d0634ab5b68b5fef` | 2026-11-09T08:38:49-05:00 | `64fee83383a587b7bc7633caa06d89fcbfa01cbdfe983d5a14ed08e7b7649a4c` |
| D11's rerun check, completed: all 17 files identical after the rerun | `docs/tcga/run/d11_rerun_check.txt` | `aa0a68610cf643fb5921d36c685019368a5bc77f` | 2026-11-09T08:56:40-05:00 | `59ba55e4d90f8fd1ed6a4f09f9d366d6402b905007f0943132d244ddfbf9a0d4` |
| D1 to D12, **after a result**: every H1 label, the borderline reading's included, reads "not evaluable" on an arm whose H1 is not evaluable, and the A4 report marks that arm's "better than S1" readings as descriptive | `docs/tcga/deviations.md` | `69c792c570a0078be2d7a834a74c0766e1e5aef0` | 2026-11-09T09:46:23-05:00 | `3fc633469e3ea9e3e01432f65a33a97f0b7736a9174219115d4755b053d75203` |
| The run's record (D12): er_back.sh changed; d12_rerun.sh and d12_compare.py added | `docs/tcga/run/README.md` | `69c792c570a0078be2d7a834a74c0766e1e5aef0` | 2026-11-09T09:46:23-05:00 | `9ba0b135fe51c28409c2528c34f986ec50d5ad3df110e43cf8b7e28b31c903a6` |
| D12's rerun check: the ResNet-50 arm's readings and A4 report file hashes, taken before the rerun | `docs/tcga/run/d12_rerun_check.txt` | `69c792c570a0078be2d7a834a74c0766e1e5aef0` | 2026-11-09T09:46:23-05:00 | `b297d7e51d079640b56494493805f76664f8de358787c14ec77048ad916b8604` |
| D12's rerun check, completed: 24 of 31 files identical; the other 7 differ only in D12's labels and marks | `docs/tcga/run/d12_rerun_check.txt` | `939948824b76f4c4212c887b2736c85412ced38c` | 2026-11-09T10:14:29-05:00 | `c482eb51e856fae2d2f9e51f1c320adce891fa0478d2dcaf5da4440410daa235` |
| The run's record (D12): the comparison's first draft would have passed a rerun that changed nothing; the end-state check that closed it | `docs/tcga/run/README.md` | `e67a514e78ce971c418384800603056a45e3d744` | 2026-11-09T10:17:21-05:00 | `8fe79683902fc0ebc263921a072bd8474aae665acf56fd52e39a7d661e5f33b7` |
| D1 to D13, **after a result**: Describe (H9) gets a stage in the run script, label-free and model-free; its named kinds of damage are suggestions only in the report (TCGA's D13, not the rehearsal's D13 cited in plan §8) | `docs/tcga/deviations.md` | `0a532e9065931a7ef837f37c3b2f6d0aa1b0ce17` | 2026-11-09T10:22:54-05:00 | `56bdd95ceadd530d9d56b8bc3c98026a5e4041237c403dad383a6acb433fd7e6` |
| The run's record (D13): er_back.sh's describe stage | `docs/tcga/run/README.md` | `0a532e9065931a7ef837f37c3b2f6d0aa1b0ce17` | 2026-11-09T10:22:54-05:00 | `07752d88d25a8b25781a1661a342696d8bf4bbebb5ca4511279dd3d7560a04eb` |
| The run's record: both arms' A3 as checked (ResNet-50 not evaluable; Virchow evaluable, with no slack on the harmless side and blur_3's partial QC noted) | `docs/tcga/run/README.md` | `b6d994eb82836d78fe9f86a99cc501e8d80e3b05` | 2026-11-14T10:13:50-05:00 | `c64dbc7ceffded10e24a974d457b0d053e2554e168a15f06d65562bc2beddfd5` |
| The Virchow arm's readings, Describe and primary stage: the SHA-256 of the 49 files they wrote, taken before any content but primary.json was opened | `docs/tcga/run/virchow_readings_sha256.txt` | `673c139c3bad2686e8f88189cafe67b49439de19` | 2026-11-14T10:38:13-05:00 | `767ab0a8743f5e93bbd6e2dde9b1588e2086796fd4887194d64971eddbe0b2c6` |
| The run's record: the Virchow manifest named | `docs/tcga/run/README.md` | `673c139c3bad2686e8f88189cafe67b49439de19` | 2026-11-14T10:38:13-05:00 | `d06f6c801a3a6d05d6fbf2bd8f6409c4f49f3b0342f826a408590e73ba793a8c` |
| D1 to D14, **after a result**: each monitor's own rates with intervals from the same draws (descriptive); pool-class counts over gate-passing runs (ER's readings not rerun) | `docs/tcga/deviations.md` | `021a79d19482e87f669e0c957469ba99c1fe6ff7` | 2026-11-14T10:49:31-05:00 | `eef5c22a50c41557e064029ae165ecc1e970a94674bf180caac1020dcd7e5803` |
| The run's record (D14): d14a_run.sh added | `docs/tcga/run/README.md` | `021a79d19482e87f669e0c957469ba99c1fe6ff7` | 2026-11-14T10:49:31-05:00 | `ad551398e744391c5b836b951da4834b31f9a51f057c0da8c160071abbdae73b` |
| D14(a)'s check: both arms' replays reproduce the committed intervals and p-values; only the Virchow arm's pool-class count differs, as D14(b) intends | `docs/tcga/run/d14a_check.txt` | `07bf9184b954e7ee291ce009c2d39e2209b98282` | 2026-11-14T10:56:27-05:00 | `f0ea52e67de825155ea5eb7e4ccf90436257a26ed087993d9e60968c1622186e` |
| D1 to D15, recorded **after the results** at the author's decision of 4 Dec: S1's standardisation and projection fitted on each arm's own training slides, a change made on 7 Nov in `59020cb`, before any model was trained or monitor run (only the Virchow arm affected; nothing rerun, no number changes) | `docs/tcga/deviations.md` | `81c7de7c0a5d428648c560d1621d0259529da907` | 2026-12-04T18:10:19-05:00 | `73c57d50867aa94e7aeba34adf31fcb314acaff0eb43c23b7452af970ef9e701` |
| D1 to D16, recorded **after the results** at the author's decision of 4 Dec: harm drops compared with the bounds exactly (previously in floating point); the sealed numbers stay as reported, with the exact-comparison readings beside them | `docs/tcga/deviations.md` | `0171db4255769aeba8a4410c424404c23d881f7e` | 2026-12-04T20:15:59-05:00 | `a1fc0364799fb0f3ed0686539148b6db72890d5fc14b907f45aa3b9c497e667e` |
| D16's check: every reading re-run with exact comparison beside the sealed one, and the counts affected | `docs/tcga/run/d16_check.txt` | `0171db4255769aeba8a4410c424404c23d881f7e` | 2026-12-04T20:15:59-05:00 | `dbd0457bb112bacb335c029ce2dd447d6fd5aad502ce65fa920b65792b43d23d` |

## Batch files (fixed by D1, generated before any monitor run)

Generated by `scripts/v02_design.py` at tcga `b86d5ea` from the sealed design files, checked (non-IHC patients only in
fold 1's held-out batches; no AO patient in the Virchow file; every case-mix resample's class counts equal the share ×
47 or × 19, rounded; 47 / 19 patients; a full batch and 20 + 20 resamples in each of the 225 fold × halving × target
cells) and regenerated byte for byte from a scratch copy.

| File (on branch `tcga`) | Commit | Committed | SHA-256 of the file at that commit |
|---|---|---|---|
| `data/tcga_brca/design_er/batches.csv` (ResNet-50 arm) | `3e342fd2fc54127d6568b6544cb0731460eaaf70` | 2026-11-07T10:22:11-05:00 | `37e396be9e4cc1c299f75f648b075e98b211df03f71c7f1f750f2fc84285aee0` |
| `data/tcga_brca/design_er/batches_virchow.csv` (Virchow arm, AO removed before drawing) | `3e342fd2fc54127d6568b6544cb0731460eaaf70` | 2026-11-07T10:22:11-05:00 | `f8d975c22cc72e38a46b44d8e39919bdb8c460a222893ed4cdbd78a8b708eccc` |

## Per-site batch files (fixed by D3, generated before any monitor run)

Generated by `scripts/v02_design.py --tss-batches` at tcga `59020cb` from the sealed design files alone (the patients
and halvings files; no label is read), checked (the sites with at least 20 primary patients in a pool: 14, and 13 on
the Virchow arm, where AO is removed before drawing; each full batch holds all of its site's patients in that pool,
non-IHC included (AN's 12); 20 resamples of 19 patients for every site and 20 of 47 for the sites with at least 47
patients, 9 and 8 on the Virchow arm; all of it in each of the 5 halvings of the fold that holds the site's pool out)
and regenerated byte for byte from a scratch copy that holds no label file. These batches are descriptive (D3): they
feed the per-site readings beside the pools and no hypothesis.

| File (on branch `tcga`) | Commit | Committed | SHA-256 of the file at that commit |
|---|---|---|---|
| `data/tcga_brca/design_er/batches_tss.csv` (ResNet-50 arm) | `67d8cbeef540cbc0a5c54c547dd2b14752c29420` | 2026-11-07T11:29:13-05:00 | `7f7d249c2ba04b7ad61423c93ba6611853b9c5974a9c4f1e0f0eaf94d54db2c7` |
| `data/tcga_brca/design_er/batches_tss_virchow.csv` (Virchow arm, AO removed before drawing) | `67d8cbeef540cbc0a5c54c547dd2b14752c29420` | 2026-11-07T11:29:13-05:00 | `f197717e138cb0240bb584665c8f9f9f6d0d2c75d1c799e1b0651c71e40fe7c3` |

## HER2 design files (generated by rule before any HER2 model was trained; HER2 plan §5)

Generated on 14 Nov 2026 by `scripts/her2_design.py` at tcga `cdbc8e2` from the ER design and the HER2 label table
(counts and strata only), before any HER2 model was trained, and sealed before the HER2 pilot (the review session's decision,
14 Nov; DR-096). HER2 keeps ER's roles; its four pools come from ER's pool rule on HER2's counts. The HER2 plan itself
is sealed here when it locks.

| File (on branch `tcga`) | Commit | Committed | SHA-256 of the file at that commit |
|---|---|---|---|
| `data/tcga_brca/design_her2/patients.csv` (each patient's site, HER2 pool and ER's role; no label) | `ea6ea1fc383ac9621adc0c896dc0e73c5350a8a6` | 2026-11-18T11:13:23-05:00 | `35a431cb836af4d90cc957f8902a72fee20ec54a8f898b569288a032bbb5f057` |
| `data/tcga_brca/design_her2/pools.csv` (site → held-out pool) | `ea6ea1fc383ac9621adc0c896dc0e73c5350a8a6` | 2026-11-18T11:13:23-05:00 | `e7d08293725dfc8137b6ac163fd185eee4510212e1e65b66f85dda27f99c418c` |
| `data/tcga_brca/design_her2/halvings.csv` (the halvings of the in-domain role, within HER2 class) | `ea6ea1fc383ac9621adc0c896dc0e73c5350a8a6` | 2026-11-18T11:13:23-05:00 | `c6d939192233b3d611b013eb78a119f37e7a2a302b9c69c13eadbfb5722436d9` |
| `data/tcga_brca/design_her2/batches.csv` (ResNet-50 arm) | `ea6ea1fc383ac9621adc0c896dc0e73c5350a8a6` | 2026-11-18T11:13:23-05:00 | `20b2d3a9b86aace9136c66182b5bf393dd723b68a4ed8565e7d52966a3881462` |
| `data/tcga_brca/design_her2/batches_virchow.csv` (Virchow arm, AO removed before drawing) | `ea6ea1fc383ac9621adc0c896dc0e73c5350a8a6` | 2026-11-18T11:13:23-05:00 | `63889bd3a5aa7d7f7b264697b832911f456f5a10633b3fe4cd918c19f6531e5a` |
| `data/tcga_brca/design_her2/batches_tss.csv` (per-site batches, ResNet-50 arm) | `ea6ea1fc383ac9621adc0c896dc0e73c5350a8a6` | 2026-11-18T11:13:23-05:00 | `06039b524b4ffe4c509ad1c7ea0cdd683eabc3e0b498e211198e6859362ed754` |
| `data/tcga_brca/design_her2/batches_tss_virchow.csv` (per-site batches, Virchow arm) | `ea6ea1fc383ac9621adc0c896dc0e73c5350a8a6` | 2026-11-18T11:13:23-05:00 | `77704280daaab5671340c9f2703e97e4b0746fef6ce7f71420aeb740c4a240ce` |

## TP53 and PRAD Gleason plans (locked 7 Dec 2026)

The TP53 plan (TP53 in BRCA and UCEC) and the PRAD Gleason plan were locked by the author on 7 Dec 2026, by one commit
on branch `tcga`. Each locked file is its lock-ready draft of 6 Dec with the title and the status paragraph changed;
the status paragraph names the draft and its hash. The label-free design files each plan fixes are sealed with it, and
each plan's text gives the same hashes. The author registers both plans on OSF, embargoed, as for ER; the registrations
are added here when they are made. Changes after the lock are numbered deviations on branch `tcga`, each sealed here
when it is made.

| File (on branch `tcga`) | Commit | Committed | SHA-256 of the file at that commit |
|---|---|---|---|
| `docs/tcga/tp53_plan.md` (the locked TP53 plan) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `a7b4a4616d2a73886ffe30ba13ab7ed17a24d280471a3dad972e43ced82329ae` |
| `docs/tcga/prad_plan.md` (the locked PRAD Gleason plan) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `4e14567fb28c1e91c58bec21fdbfe9be0cef6e611f1a5ef584a574b200069237` |
| `data/tcga_brca/design_tp53/patients.csv` (each patient's site, pool and role; no label) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `770c3f41ee828ccd39184c8428a5bfd7d154d1daee3ca09ecbb503be5b5c45f9` |
| `data/tcga_brca/design_tp53/pools.csv` (site → held-out pool) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `784262e0f44004cfb97929104691dcda4160463bf49dff18a06ea69792409616` |
| `data/tcga_brca/design_tp53/halvings.csv` (the halvings of the in-domain role, within TP53 class) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `f3e3febef89d8d5bff1f8098f9808f0e73279ffc9c521bb0734f81b433558f15` |
| `data/tcga_brca/design_tp53/batches.csv` (ResNet-50 arm) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `0ebd18c33be92b3b210069030d3601d08191cd6a09d3b3344ff1f291ade6f9af` |
| `data/tcga_brca/design_tp53/batches_virchow.csv` (Virchow arm) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `6931047b6782770b76198fd74aa8c87fe926a8bab7dc9bcd28101102eacd3ac1` |
| `data/tcga_brca/design_tp53/batches_tss.csv` (per-site batches, ResNet-50 arm) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `52aad23e27c148939281800b3984ae6463eda37713fb539f2c75f7728ef26a0b` |
| `data/tcga_brca/design_tp53/batches_tss_virchow.csv` (per-site batches, Virchow arm) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `2b29a26b16ecc9e751f2388ea640e0b790e4fe710d8b245db9c275753d6a7bbd` |
| `data/tcga_ucec/design_tp53/patients.csv` (each patient's site, pool and role; no label) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `97c38f41016f700fa1d15bbd00d0231ae422813ebd537b4bb67d1264c4be05e4` |
| `data/tcga_ucec/design_tp53/pools.csv` (site → held-out pool) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `bb8fc302efbb487b7d66101e9fe62003ac0da7e2ff43d19865ae65edee66e144` |
| `data/tcga_ucec/design_tp53/halvings.csv` (the halvings of the in-domain role, within TP53 class) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `c9fa76c86dac230cea3996458a6abf2115127d510ab0e53e607f66bdde9d97ad` |
| `data/tcga_ucec/design_tp53/batches.csv` (ResNet-50 arm) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `572fa65cc7050958a910177b1d53fd986e3b3116d931693ec733d6957f4bae4c` |
| `data/tcga_ucec/design_tp53/batches_virchow.csv` (Virchow arm) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `6d4ddc7f922669d7e8492e01487ee0dc5b70d9d89d17669f157aa367babf3a57` |
| `data/tcga_ucec/design_tp53/batches_tss.csv` (per-site batches, ResNet-50 arm) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `9a88fb8db1f2c32e73a6eef8c9e4087c125b8889424cab330e21fca0435ec748` |
| `data/tcga_ucec/design_tp53/batches_tss_virchow.csv` (per-site batches, Virchow arm) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `4ce19564a7cb237108bec80fdb0313076b7604eeb93a9a2f7065a30a042cacdb` |
| `data/tcga_prad/design_gleason/patients.csv` (each patient's site, pool and role; no label) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `9e182f65c7aada2983b0f6e0898e504b0787075f5049b3fa8a9c54def6ffee85` |
| `data/tcga_prad/design_gleason/pools.csv` (site → held-out pool) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `2d32247661010ac8e1d30e4ce4697b029b9921b15936e5b6d746a53b96543536` |
| `data/tcga_prad/design_gleason/halvings.csv` (the halvings of the in-domain role, within Gleason class) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `d8f7aa45c0b216cb731d808453e7c088d945a4038acf5b1a0bc2c11ca405f7f7` |
| `data/tcga_prad/design_gleason/batches.csv` (ResNet-50 arm) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `20da35ea1289004015adb6a065e47f1da694efc607544e6091b6678d437f07e1` |
| `data/tcga_prad/design_gleason/batches_virchow.csv` (Virchow arm) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `66b7a371ac3cf31cd24369cd5f0ec07b530ea48fa60f8d684045ed3c444c34f0` |
| `data/tcga_prad/design_gleason/batches_tss.csv` (per-site batches, ResNet-50 arm) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `10d651cda2095121bdb624e812f96364f7825b7744d263e2830df16d663f8055` |
| `data/tcga_prad/design_gleason/batches_tss_virchow.csv` (per-site batches, Virchow arm) | `92a1781af88ee12439c17669dea527b3e1b89c04` | 2026-12-07T11:40:08-05:00 | `10d651cda2095121bdb624e812f96364f7825b7744d263e2830df16d663f8055` |

Check: `git show <commit>:<path> | sha256sum`.

## TP53 OSF registration (added 10 Dec 2026)

The locked TP53 plan is registered on OSF with the OSF Preregistration template: **https://osf.io/jxzq8**, submitted on
10 Dec 2026 and embargoed until 2028-05-07. The PRAD Gleason plan's registration is added here when it is made. The
five attached files:

| Attached file | SHA-256 |
|---|---|
| `plan.md` (the locked TP53 plan, identical to `docs/tcga/tp53_plan.md` above) | `a7b4a4616d2a73886ffe30ba13ab7ed17a24d280471a3dad972e43ced82329ae` |
| `plan.pdf` (a rendering of `plan.md`) | `222ade0f521da4e7248e7cf794da79f9b31ed5cbef77e15700c76b49ef86d090` |
| `seal.txt` (the upload set's seal record) | `c1e739f9cfba00b8590d52f793e77a9e2aa42d54d3b0dcc0c6ab47ffd830e2f2` |
| `design_files.zip` (the 14 TP53 design files above, named `brca_design_<file>.csv` and `ucec_design_<file>.csv`) | `80d5dfc1a62ba80693f8d364d9f5d7ac5dfa83a853baaa859c516c1149634751` |
| `slides_and_doses.zip` (each cohort's slide table and GDC file manifest, and `doses.txt`) | `ce93eee8ee9ce9fc2dbdca41c7dff233eb4bb94aa35b889d84340da284a2cc0c` |

As for ER, OSF allowed five files, so the design files and the slide and dose lists were attached as two archives.
Both archives were extracted on 10 Dec: the 14 design files are byte-identical to the files sealed above, and all 19
members of both archives match the SHA-256 listed in `seal.txt`. The slide tables carry no label (slide, patient, site,
scanner and header fields, and the role); `doses.txt` lists each cohort's doses with their committed strengths (BRCA
17, UCEC 20).

A correction to the section above: besides the title and the status paragraph, the TP53 lock changed the plan's one
reference to the PRAD plan's file name, from `prad_plan_DRAFT.md` to `prad_plan.md`. The plan's status paragraph and
`seal.txt` state this; nothing else differs from the draft.

## TP53 and PRAD deviations and clarifications (on branch `tcga`; added 10 Dec 2026)

D1 of each plan was committed on 7 Dec, after the lock and before either plan's OSF registration, and is sealed here
with the TP53 registration.
TP53 D2 was committed on 11 Dec, after the final TP53 models were trained and before any TP53 result, and is sealed
here the same day (row added 11 Dec 2026).

| Entry | File | Commit | Committed | SHA-256 of the file at that commit |
|---|---|---|---|---|
| TP53 D1, a clarification: ER's histology-standardised real-pool reading does not carry to this plan; the power note's figures, where §13.3 governs; written before any TP53 result | `docs/tcga/tp53_deviations.md` | `8341694777b0f193e05a2ccc2e5ff31a0694a5d2` | 2026-12-07T12:04:31-05:00 | `5b6eba33fa043319ea618220ae86ba853ec0f851f1056fa5dc094c63fb7bbe12` |
| PRAD D1, a clarification: the power note's figures, where §13.3 governs; ER's histology-standardised real-pool reading does not carry to this plan; written before any PRAD result | `docs/tcga/prad_deviations.md` | `8341694777b0f193e05a2ccc2e5ff31a0694a5d2` | 2026-12-07T12:04:31-05:00 | `52bd02491be262a848ec569cd084cb7156ecf3c18525bb684b2dff5311a5b699` |
| TP53 D2, a deviation and a clarification, written before any TP53 result: the exactly paired view of doses that QC empties in part, carried for each arm, descriptive only, with the removed slides' TP53-class mix; the label of UCEC's Virchow primary, a direct replication | `docs/tcga/tp53_deviations.md` | `b0286e429b5a9efcff9b40c50892664c01d9455f` | 2026-12-11T08:25:34-05:00 | `e8b8b2fcad8132c17aa73ecf70be9cf43e2cda858be87513d28fd31d3f5dcb72` |

Check: `git show <commit>:<path> | sha256sum`.
