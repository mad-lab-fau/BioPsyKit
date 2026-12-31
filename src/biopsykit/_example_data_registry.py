"""SHA256 registry of the files in ``example_data``, used to verify downloads and cached copies.

When a file in ``example_data`` is added or changed, commit it first, then update the hash here and set
``EXAMPLE_DATA_COMMIT`` to the commit that contains the new content. The commit must stay reachable on GitHub
(merge it with a merge commit, do not squash or rebase it).
"""

# the entries with long file names cannot be wrapped
# ruff: noqa: E501

#: Commit of the BioPsyKit repository the example data is downloaded from.
EXAMPLE_DATA_COMMIT = "698dac33962fcf2a2a186300b6f4ce6572a8a54d"

#: File name relative to ``example_data`` mapped to its SHA256 hash.
EXAMPLE_DATA_REGISTRY = {
    "condition_list.csv": "sha256:27c1d35d590ecbacef9998e642e67c280b52854bc006a8d33b8138993ed4e3aa",
    "cortisol_sample.csv": "sha256:9167dc6504ff149760cce9f3e95825c945d94149e262f4d6af6eac98aae7e0ee",
    "cortisol_sample_plate.xlsx": "sha256:1ccffb3b38dc8fa084bb29705d1348d0928e2804331b9472363b171e0dae186f",
    "cortisol_sample_stats.csv": "sha256:79f391b97c6d2e23bd09c37e14b8f69aa556114074903952fbdb7e8cad6c84dd",
    "ecg/ecg_sample_Vp01.bin": "sha256:4141cec9004eda446091fe5180e2fec5229aba7c9734aac376efe80a1a5968f0",
    "ecg/ecg_sample_Vp02.bin": "sha256:5e36f9f87f68254f6f7576d128e80d66309d5c7c9bb1177bb6db046227f8d32e",
    "ecg_processing_results/hr_result_Vp01.xlsx": "sha256:99fffa085b9652a9c3dd5793ef0716f194f1ca55e9ad18b401970a54f7bd7b93",
    "ecg_processing_results/hr_result_Vp02.xlsx": "sha256:1a79fa791397a61b22578ca65b0d910e4479d90f404da2d1b7a80869bacfd9e8",
    "ecg_processing_results/rpeaks_result_Vp01.xlsx": "sha256:d0e0237bd68103d08595e175e1fb9f488ddb2961a3faad1b2455a8b00397e6c3",
    "ecg_processing_results/rpeaks_result_Vp02.xlsx": "sha256:cd6471b22dbc4773f3b9932a86b812bcf413528742af27ebbb68d4f84889c098",
    "ecg_results/hr_result_Vp01.xlsx": "sha256:1a652032f8c0ccaa3af672280a79bf6545a56d08aefef0902bfa9d0d7937f4f2",
    "ecg_results/hr_result_Vp02.xlsx": "sha256:184a93faba97d2826579bf8be9cf55cddead3d803135fab9898597006c88c941",
    "ecg_time_log.xlsx": "sha256:f3cf7acde4fdaa3ff711208807ae5eff0d33da51d8e619d2cba97e5ca476bba7",
    "eeg_muse_example.csv": "sha256:ee389cbba16f080711d3841a0858bbd27fb7c5047dab54e55da4ee2e145cb02c",
    "hr_ensemble_sample.xlsx": "sha256:80161c03af725dbfa67da7fc9309c898dc4cf8dae3004aa1413ce935e129340b",
    "hr_ensemble_sample_normalized.xlsx": "sha256:45425cf5d2296ff22c0c92b93fb0fc906260af6258fa4a04ef311c6ac0944e48",
    "hr_result_sample.csv": "sha256:0b278c7fbd30cb73ab22a1294828b954794808364bdd7ff8b332ff7a11455313",
    "hr_sample_mist.xlsx": "sha256:4b01b2e9f668dec4e762dfbfb4a884e17834dd046df32b6e891477e6ca3f2434",
    "questionnaire_sample.csv": "sha256:70bc75d11a2daf0ca166b6f6155727246090f770792fa7fe4dbd4a67d844d263",
    "questionnaire_sample_wrong_range.csv": "sha256:03f3400daf1cc440dd928103e587e8082787c42f7fa170b106fe8070f1efa736",
    "saliva_sample_mean_se.xlsx": "sha256:49c942d38814a5a4fffbbe7bf48fd95a3d258522043b430c29cc6799d862048a",
    "sleep/raw_sleep-monitor_hr.csv": "sha256:fa3ca7b88447f5bf72fedb669a6e7d8fc641dfd944faf29fa652795f7dbcde27",
    "sleep/raw_sleep-monitor_respiratory-rate.csv": "sha256:30629563e4b7101a36eea442254dd2c93b063305e2180d22bd8369786bbcf9a0",
    "sleep/raw_sleep-monitor_sleep-state.csv": "sha256:77b1045d5d74615094ef9febc3394d7c83963b75ddf7f41eb87b023b142771cd",
    "sleep/raw_sleep-monitor_snoring.csv": "sha256:abd17b3be42cab6dbfa0b97cc0bfecaa09b308b57023d5d21f6e2b9301e42a66",
    "sleep/sleep.csv": "sha256:c54ab494a31961961424f7c9e3ee18e41c08de89b8104896881005aef8023ff3",
    "sleep_imu/sleep_imu_sample_01.bin": "sha256:e598696c3b20c80be57efcebca4de50214a76c22856e845c68a3b8630fb99eac",
    "stats_sample.csv": "sha256:e118bb26cff4887a3e379358cb8ddb4815e4bc77669cdc03463b6369cc5a581a",
    "stroop/condition_list.csv": "sha256:008a8bab77a3a4ae42ce8f9a24ab88e5deee88391ab0c6036ade98b965238424",
    "stroop/dict_phase_stroop.xlsx": "sha256:a23a9852817d28c07818ef89272bacf35f416dad7d6c4b5949f72d7f47b4da6c",
    "stroop/test/stroopwithcontrolkeyboard_raw_VP13_2020-12-13-15-52-02-005.iqdat": "sha256:a3d542788ae47f668bf6e02b1382c26e119de4795b9762f60e014e74ff30fdf3",
    "stroop/test/stroopwithcontrolkeyboard_raw_VP13_2020-12-13-15-56-21-444.iqdat": "sha256:904bd841596fa77774cddc08ed1f4712a1b3cdd3d2b01fb95cadcc25e1f8bfb9",
    "stroop/test/stroopwithcontrolkeyboard_raw_VP13_2020-12-13-15-58-04-029.iqdat": "sha256:99a00fc5c18851f7b7894bdce4c5bc811dd50884a2fb3b2ee8108d587b50debf",
    "stroop/test/stroopwithcontrolkeyboard_raw_VP21_2020-12-16-14-27-46-323.iqdat": "sha256:f0998629cdce6003e6f8fdbe120280944cf988fd8567190b001dad0bbc913a67",
    "stroop/test/stroopwithcontrolkeyboard_raw_VP21_2020-12-16-14-33-22-099.iqdat": "sha256:1b11d6a801a7a101e7d2998a14ba95b3d6097bc09254637a296534963fddd4a8",
    "stroop/test/stroopwithcontrolkeyboard_raw_VP21_2020-12-16-14-36-03-481.iqdat": "sha256:376c27a9aafc7c44eff405c71d6718ef96e30c4e5d06b2d2abeb78d25b252bd3",
    "stroop_raw_VP13.iqdat": "sha256:a3d542788ae47f668bf6e02b1382c26e119de4795b9762f60e014e74ff30fdf3",
    "stroop_summary_VP13.iqdat": "sha256:73444da31622dadb938dfe6dbaac74c125983bb22551822e1a74d2bd024fda93",
}
