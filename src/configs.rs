pub const _BLUEISH: [f32; 4] = [209.0 / 255.0, 227.0 / 255.0, 1.0, 1.0];
pub const _WHITE: [f32; 4] = [1.0; 4];
pub const _BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
pub const _REDISH: [f32; 4] = [200.0 / 255.0, 9.0 / 255.0, 9.0 / 255.0, 1.0];

macro_rules! apply_config_object {
    ( $pc:expr, $conf:expr ) => {{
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
    ( $pc:expr, $conf:expr ) => {{
        $pc.mix = $conf.mix_pixel;
        $pc.background_color = $conf.background_color;
    }};
}

macro_rules! apply_config_post {
    ( $pc:expr, $conf:expr ) => {{
        $pc.background_color = $conf.background_color;
        $pc.mid_color = $conf.mid_color;
        $pc.particle_color = $conf.particle_color;
        $pc.stops = $conf.stops;
    }};
}

pub(crate) use apply_config_object;
pub(crate) use apply_config_pixel;
pub(crate) use apply_config_post;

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
    pub abcd_animation: [f32; 5],
    pub background_color: [f32; 4],
    pub mid_color: [f32; 4],
    pub particle_color: [f32; 4],
    pub mul: f32,
    pub stops: [f32; 3],
    pub reset_every_frame: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ConfigFile {
    pub(crate) configs: Vec<Config>,
}
