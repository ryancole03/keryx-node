use std::{env, fs, path::Path};

use rothschild::{devnet_address, parse_private_key};
use secp256k1::rand::thread_rng;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let path = env::args().nth(1).ok_or("usage: demo-keygen <private-key-file>")?;
    let key_hex = if Path::new(&path).exists() {
        fs::read_to_string(&path)?.trim().to_owned()
    } else {
        let (secret, _) = secp256k1::generate_keypair(&mut thread_rng());
        let key_hex = secret.display_secret().to_string();
        fs::write(&path, format!("{key_hex}\n"))?;
        key_hex
    };
    let key = parse_private_key(&key_hex)?;
    println!("{}", String::from(&devnet_address(&key)));
    Ok(())
}
