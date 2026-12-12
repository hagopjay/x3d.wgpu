//! The README's "Viewer controls" block is the window's own key help, word for word.
#![cfg(feature = "window")]

#[test]
fn the_readme_key_table_is_the_viewer_help() {
    let readme = include_str!("../../../README.md");
    let help = x3d_render::viewer::HELP;
    assert!(
        readme.contains(&format!("```text\n{help}\n```")),
        "README.md's Viewer controls block differs from viewer::HELP; paste HELP into it:\n{help}"
    );
}
