// SPDX-License-Identifier: GPL-3.0-only
//! What the binary says it was built for, against the manifest.

use std::process::Command;

/// `--built-for` prints the accelerator this binary runs on, spelled as the
/// manifest spells it, and exits. `just stage` writes it into the `build.json`
/// beside the binary, as that file's `accel`. The variables a daemon sets are
/// absent, as they are under `just stage`.
#[test]
fn the_binary_names_the_accelerator_it_was_built_for() {
    let output = Command::new(env!("CARGO_BIN_EXE_super-voice-backend-kokoro"))
        .arg("--built-for")
        .env_remove("SUPER_VOICE_BACKEND_SOCKET")
        .output()
        .expect("run the backend");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8(output.stdout).expect("UTF-8"), "cpu\n");

    let mut accels = include_str!("../backend.toml")
        .lines()
        .filter_map(|line| line.trim().strip_prefix("accel = "))
        .peekable();
    assert!(accels.peek().is_some(), "no asset declares an accel");
    assert!(
        accels.all(|accel| accel == "\"cpu\""),
        "an asset in backend.toml is not for the CPU"
    );
}
