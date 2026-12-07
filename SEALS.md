# Seals

Every test was sealed before it ran: the code was fingerprinted in a seal document with the predictions, and the seal was timestamped
with OpenTimestamps (Bitcoin-anchored) before the run. The documents are kept private; their SHA-256 hashes and timestamp proofs are
published here (verify with the `ots` client: `ots verify -d <hash> seals/<test>/<file>.ots`).

| Test | Document | SHA-256 | Timestamp proof |
|---|---|---|---|
| robo1 | RESULTS_ROBO1.md | `8916d8d3173682bdd0584b5b4fdc1eb6b1cc9b8fd929cc47e426b2de41b633b3` | — |
| robo1 | SEAL_ROBO1.md | `4fbcb2f2a6f43fbb54950b64778ceacc4159c2adb39e276779940236bbc58b62` | seals/robo1/SEAL_ROBO1.md.ots |
| robo2 | RESULTS_ROBO2.md | `6cc5239fd42602d82a02eafbd5547d437d1a094a0327f64bad6011c589f8b9f4` | — |
| robo2 | SEAL_ROBO2.md | `26cfb91f2d84be71e925f6e42c050a367310f45da1eea74952341af96893da97` | seals/robo2/SEAL_ROBO2.md.ots |
| robo3 | RESULTS_ROBO3.md | `6ea9eaea9096998be06e1c7ce3e077232520d49f0704b3ea0dd6c4b4d57633d6` | — |
| robo3 | SEAL_ROBO3.md | `8739bc3f7eeacff3e0d458c5053b5c353888ead1fba75125e94cbfd2c8b2f291` | seals/robo3/SEAL_ROBO3.md.ots |
| robo4 | RESULTS_ROBO4.md | `3262bf96091221c0520ad751f902aa2ac9b83d89cea0050a790e03bbbc2e749c` | — |
| robo4 | SEAL_ROBO4.md | `e83c3a94b861bd75f1f4bcf282206c51bbc4c0210b669e6e9462785c363049d7` | seals/robo4/SEAL_ROBO4.md.ots |
| robo5 | RESULTS_ROBO5.md | `a67a2be84b16072191570d30231a769c7313c4417c5f162c085ce3771429de92` | — |
| robo5 | SEAL_ROBO5.md | `1fdd80fcb700de5a5e57f6edd047c639175d58ba87ae6f7ad966facebc729df1` | seals/robo5/SEAL_ROBO5.md.ots |
| robo6 | RESULTS_ROBO6.md | `fb19ce50ba34ddc1b2a9aa66d4a4099c60240f27b6332b4b0ea3415616da9976` | — |
| robo6 | SEAL_ROBO6.md | `d575bd9daa27c34be0513fa4686236a3e9a7f8f613986fa05e2239dc5ca3b514` | seals/robo6/SEAL_ROBO6.md.ots |
| robo7 | RESULTS_ROBO7.md | `97c7336b5bdd0bd5bce1dbdd932245479b81bca056496e1930a9246d9fca76c7` | — |
| robo7 | SEAL_ROBO7.md | `990e0eda9102c4deeb4713c23d722aa98970be460f2ca48d32c38a1d88676971` | seals/robo7/SEAL_ROBO7.md.ots |
