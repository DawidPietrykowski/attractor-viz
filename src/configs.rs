pub const BLUEISH: [f32; 4] = [209.0 / 255.0, 227.0 / 255.0, 1.0, 1.0];
pub const WHITE: [f32; 4] = [1.0; 4];
pub const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
pub const REDISH: [f32; 4] = [200.0 / 255.0, 9.0 / 255.0, 9.0 / 255.0, 1.0];

macro_rules! apply_config_object {
    ( $pc:ident, $conf:ident ) => {{
        $pc.dt = $conf.dt;
        $pc.mix = $conf.mix_object;
        $pc.iterations = $conf.iterations;
        $pc.attractor_function = $conf.function as i32;
        $pc.abcd = $conf.abcd;
        $pc.background_color = $conf.background_color;
        $pc.particle_color = $conf.particle_color;
    }};
}

macro_rules! apply_config_pixel {
    ( $pc:ident, $conf:ident ) => {{
        $pc.mix = $conf.mix_pixel;
        $pc.background_color = $conf.background_color;
    }};
}

pub(crate) use apply_config_object;
pub(crate) use apply_config_pixel;

use serde::{Deserialize, Serialize};

#[repr(i32)]
#[allow(dead_code)]
#[derive(PartialEq, Debug, Copy, Clone, Serialize, Deserialize)]
pub enum AttractorFunction {
    Lorentz = 0,
    Clifford = 1,
    Dream = 2,
}

#[derive(PartialEq, Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub name: String,
    pub dt: f32,
    pub mix_pixel: f32,
    pub mix_object: f32,
    pub count: u32,
    pub iterations: i32,
    pub function: AttractorFunction,
    pub abcd: [f32; 4],
    pub background_color: [f32; 4],
    pub particle_color: [f32; 4],
    pub mul: f32
}

// #[allow(dead_code)]
// pub const SMALL_CONFIG: Config = Config {
//     name: "Small lorentz",
//     dt: 0.1,
//     mix_pixel: 0.05,
//     mix_object: 0.99,
//     count: 5000,
//     iterations: 100,
//     function: AttractorFunction::Lorentz,
//     abcd: [10.0, 28.0, 2.667, 0.0],
//     background_color: BLUEISH,
//     particle_color: BLACK,
// };
//
// #[allow(dead_code)]
// pub const LARGE_CONFIG: Config = Config {
//     name: "Large lorentz",
//     dt: 1.5,
//     mix_pixel: 0.15,
//     mix_object: 0.99,
//     count: 100_000,
//     iterations: 10,
//     function: AttractorFunction::Lorentz,
//     abcd: [10.0, 28.0, 2.667, 0.0],
//     background_color: BLUEISH,
//     particle_color: BLACK,
// };
//
// #[allow(dead_code)]
// pub const CLIFFORD_CONFIG: Config = Config {
//     name: "Clifford",
//     dt: 0.3,
//     mix_pixel: 0.02,
//     mix_object: 0.999,
//     count: 100_000,
//     iterations: 30,
//     function: AttractorFunction::Clifford,
//     abcd: [-1.7, 1.8, -1.9, -0.4],
//     background_color: BLUEISH,
//     particle_color: REDISH,
// };
//
// #[allow(dead_code)]
// pub const DREAM_CONFIG: Config = Config {
//     name: "Dream",
//     dt: 0.3,
//     mix_pixel: 0.15,
//     mix_object: 0.99,
//     count: 100_000,
//     iterations: 30,
//     function: AttractorFunction::Dream,
//     abcd: [-2.8276, 1.2813, 1.9655, 0.597],
//     background_color: BLACK,
//     particle_color: WHITE,
// };
//
// pub static ALL_CONFIGS: [Config; 4] = [SMALL_CONFIG, LARGE_CONFIG, CLIFFORD_CONFIG, DREAM_CONFIG];

#[derive(Debug, Serialize, Deserialize)]
pub struct ConfigFile {
    pub(crate) configs: Vec<Config>,
}

// pub fn load_configs() -> ConfigFile<'static> {
// }
