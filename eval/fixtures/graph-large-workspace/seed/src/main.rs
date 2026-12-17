use graph_large_workspace::mod_03::alpha_lookup;
use graph_large_workspace::mod_11::bravo_lookup;
use graph_large_workspace::mod_23::charlie_lookup;
use graph_large_workspace::mod_37::delta_lookup;
use graph_large_workspace::mod_47::echo_lookup;

fn main() {
    println!("alpha: {}", alpha_lookup("  Alpha Key "));
    println!("bravo: {}", bravo_lookup("Bravo Key"));
    println!("charlie: {}", charlie_lookup(" Charlie Key  "));
    println!("delta: {}", delta_lookup("Delta Key"));
    println!("echo: {}", echo_lookup("  Echo Key"));
}
