mod configs;
mod vulkan_engine;

use closure::closure;
use egui_winit_vulkano::egui;
use egui_winit_vulkano::egui::{emath, Response, ScrollArea, Slider};
use rand::prelude::ThreadRng;
use rand::Rng;
use std::sync::Arc;
use std::time;
use egui_winit_vulkano::egui::color_picker::Alpha;
use egui_winit_vulkano::egui::ecolor::{gamma_from_linear, linear_from_gamma};

use vulkano::buffer::{BufferContents, BufferUsage};
use vulkano::command_buffer::{CommandBufferUsage, PrimaryAutoCommandBuffer};

use vulkano::descriptor_set::{PersistentDescriptorSet, WriteDescriptorSet};

use vulkano::memory::allocator::MemoryUsage;
use vulkano::pipeline::ComputePipeline;

use crate::configs::*;
use winit::event::{DeviceEvent, ElementState, Event, MouseButton, VirtualKeyCode, WindowEvent};
use winit::event_loop::ControlFlow;

use crate::vulkan_engine::Engine;

#[derive(BufferContents, Clone, Copy)]
#[repr(C)]
struct ShaderObject {
    camera_position: [f32; 4],
    // 4 * 4  16
    camera_rotation: [f32; 4],
    // 4 * 4  32
    pixel_offset: [f32; 2],
    // 4 * 2  40
    screen_size: [i32; 2],
    // 4 * 2  48
    iterations: i32,
    // 4      52
    seed: f32,
    // 4      56
    object_count: i32,
    // 4      60
    _sample: i32,
    // 4      64
    _samples: i32,
    // 4      68
    dt: f32,
    // 4      72
    mouse_movement: [f32; 2], // 4 * 2  80
}

#[derive(BufferContents, Clone, Copy)]
#[repr(C)]
struct AttractorObject {
    position: [f32; 4],
}

struct GuiConfigs {
    selected_config: Config,
    reset_each_frame: bool,
    slider_range: f32,
    animated_values: [f32; 4],
}

fn generate_ui(ctx: egui::Context, gui_config: &mut GuiConfigs, available_configs: Vec<Config>) {
    egui::CentralPanel::default().show(&ctx, |ui| {
        ui.vertical_centered(|ui| {
            ScrollArea::vertical().id_source("source").show(ui, |ui| {
                ui.spacing_mut().slider_width = 300.0;
                ui.add(
                    Slider::new(&mut gui_config.selected_config.dt, 0.0..=5.0)
                        .step_by(0.0001)
                        .fixed_decimals(3)
                        .smart_aim(false)
                        .drag_value_speed(0.05)
                        .text("dT")
                        .suffix("s"),
                );
                for (i, val) in gui_config.selected_config.abcd.iter_mut().enumerate() {
                    ui.add(
                        add_ranged_slider(val, -gui_config.slider_range..=gui_config.slider_range)
                            .text(String::from("abcd".chars().nth(i).unwrap())),
                    );
                }
                for (i, val) in gui_config.animated_values.iter_mut().enumerate() {
                    ui.add(
                        add_ranged_slider(val, -0.01..=0.01)
                            .fixed_decimals(5)
                            .step_by(0.00001)
                            .text(String::from("abcd".chars().nth(i).unwrap())),
                    );
                }
                ui.horizontal_wrapped(|ui| {
                    available_configs.iter().for_each(|c| {
                        if ui
                            .add(egui::widgets::SelectableLabel::new(
                                gui_config.selected_config == *c,
                                c.clone().name,
                            ))
                            .clicked()
                        {
                            gui_config.selected_config = c.clone();
                        }
                    });
                });
                ui.add(Slider::new(&mut gui_config.slider_range, 0.01..=50.0).text("range"));
                ui.add(
                    Slider::new(&mut gui_config.selected_config.iterations, 1..=500)
                        .text("iterations"),
                );
                ui.add(
                    Slider::new(&mut gui_config.selected_config.mix_pixel, 0.0..=0.5)
                        .text("mix pixel"),
                );
                ui.add(
                    Slider::new(&mut gui_config.selected_config.mix_object, 0.9..=0.9999)
                        .text("mix object"),
                );
                ui.add(Slider::new(&mut gui_config.selected_config.mul, 0.0..=100.0).text("multiplier"));
                ui.add(
                    Slider::new(&mut gui_config.selected_config.count, 1..=1_000_000).text("count"),
                );
                ui.add(egui::Checkbox::new(
                    &mut gui_config.reset_each_frame,
                    "Reset after drawing",
                ));
                ui.horizontal_centered(|ui|{
                    color_edit_button_rgb4(ui, &mut gui_config.selected_config.particle_color);
                    color_edit_button_rgb4(ui, &mut gui_config.selected_config.background_color);
                });
            })
        });
    });
}

fn config_from_gui(gui_config: &GuiConfigs) -> Config {
    // Config {
    //     name: gui_config.selected_config.name.clone(),
    //     count: gui_config.selected_config.count,
    //     dt: gui_config.selected_config.dt,
    //     mix_object: gui_config.selected_config.mix_object,
    //     mix_pixel: gui_config.selected_config.mix_pixel,
    //     iterations: gui_config.selected_config.iterations,
    //     function: gui_config.selected_config.function,
    //     abcd: gui_config.selected_config.abcd,
    //     background_color: gui_config.selected_config.background_color,
    //     particle_color: gui_config.selected_config.particle_color,
    //     mul: gui_config.selected_config.mul,
    // }
    gui_config.selected_config.clone()
}

#[allow(dead_code)]
fn main() {
    let configs = serde_yaml::from_str::<ConfigFile>(include_str!("configs.yaml"))
        .expect("Failed to parse YAML.")
        .configs;

    println!("{:?}", configs);

    let mut engine: Engine = Engine::new();

    mod cs_o {
        vulkano_shaders::shader! {
            ty: "compute",
            path: "attractors.comp"
        }
    }

    mod cs_p {
        vulkano_shaders::shader! {
            ty: "compute",
            path: "attractors_pixel.comp"
        }
    }

    let compute_pipeline_object = engine.create_pipeline(
        cs_o::load(engine.device.clone()).expect("failed to create shader module"),
    );
    let compute_pipeline_pixel = engine.create_pipeline(
        cs_p::load(engine.device.clone()).expect("failed to create shader module"),
    );

    let mut push_constants_object = cs_o::PushConstants {
        dt: 1.0,
        mix: 0.99,
        mouse_movement: [0.0, 0.0],
        screen_size: [1024, 1024],
        iterations: 1,
        attractor_function: 0,
        abcd: [0.0, 0.0, 0.0, 0.0],
        background_color: [0.0, 0.0, 0.0, 0.0],
        particle_color: [0.0, 0.0, 0.0, 0.0],
    };

    let mut push_constants_pixel = cs_p::PushConstants {
        background_color: [0.0, 0.0, 0.0, 0.0],
        pass: 0_i32,
        mix: 0.1,
    };
    let mut selected_config: Config = configs.get(4).expect("Config list empty").clone();
    let mut left_mb_down = false;
    let mut reset_next = false;
    let mut attractor_count: usize = selected_config.count as usize;
    apply_config_object!(push_constants_object, selected_config);
    apply_config_pixel!(push_constants_pixel, selected_config);

    let mut gui_config: GuiConfigs = GuiConfigs {
        animated_values: [0.0; 4],
        selected_config: selected_config.clone(),
        reset_each_frame: false,
        slider_range: 50.0,
    };

    let attractor_objects: Vec<AttractorObject> = generate_random_objects(1.0, attractor_count);
    let mut descriptor_set_object =
        get_object_buffer_descriptor(&mut engine, &compute_pipeline_object, attractor_objects);

    let pixel_command_buffer =
        get_pixel_command_buffer(&mut engine, &compute_pipeline_pixel, push_constants_pixel);
    engine.dispatch(pixel_command_buffer).wait(None).unwrap();
    push_constants_pixel.pass += 1;

    let mut last_time = time::Instant::now();
    engine
        .event_loop
        .take()
        .unwrap()
        .run(closure!(|event, _, cf| {
            match event {
                Event::RedrawEventsCleared => {
                    engine.egui.immediate_ui(|gui| {
                        let ctx = gui.context();
                        generate_ui(ctx, &mut gui_config, configs.to_vec());
                    });

                    let tmp_conf = config_from_gui(&gui_config);
                    apply_config_object!(push_constants_object, tmp_conf);
                    apply_config_pixel!(push_constants_pixel, tmp_conf);

                    if selected_config.name != gui_config.selected_config.name {
                        selected_config = gui_config.selected_config.clone();
                        apply_config_object!(push_constants_object, selected_config);
                        apply_config_pixel!(push_constants_pixel, selected_config);
                        push_constants_pixel.pass = 0;
                        reset_next = true;

                        println!("{:?}", gui_config.selected_config.particle_color);
                        println!("{:?}", push_constants_object.particle_color);
                    }
                    for (i, val) in gui_config.animated_values.iter().enumerate() {
                        gui_config.selected_config.abcd[i] += val;
                    }
                    if gui_config.reset_each_frame || reset_next {
                        reset_next = false;
                        attractor_count = gui_config.selected_config.count as usize;
                        let attractor_objects =
                            generate_random_objects(gui_config.selected_config.mul, attractor_count);
                        descriptor_set_object = get_object_buffer_descriptor(
                            &mut engine,
                            &compute_pipeline_object,
                            attractor_objects,
                        );
                    }
                    let object_command_buffer = Arc::new(engine.create_command_buffer(
                        descriptor_set_object.clone(),
                        compute_pipeline_object.clone(),
                        [attractor_count as u32, 1, 1],
                        push_constants_object,
                        CommandBufferUsage::OneTimeSubmit,
                    ));
                    engine.dispatch(object_command_buffer).wait(None).unwrap();

                    let pixel_command_buffer = get_pixel_command_buffer(
                        &mut engine,
                        &compute_pipeline_pixel,
                        push_constants_pixel,
                    );
                    engine.dispatch(pixel_command_buffer).wait(None).unwrap();

                    // println!(
                    //     "Time ms: {}",
                    //     (time::Instant::now() - last_time).as_millis()
                    // );

                    last_time = time::Instant::now();

                    push_constants_pixel.pass = 1;
                    push_constants_object.mouse_movement[0] = 0.0;
                    push_constants_object.mouse_movement[1] = 0.0;
                }
                Event::DeviceEvent {
                    event: DeviceEvent::MouseMotion { delta },
                    ..
                } => {
                    let (x, y) = delta;
                    if left_mb_down {
                        push_constants_object.mouse_movement[0] = x as f32;
                        push_constants_object.mouse_movement[1] = y as f32;
                    }
                }
                Event::WindowEvent {
                    ref event,
                    window_id,
                } => match event {
                    WindowEvent::MouseInput { state, button, .. } => {
                        if *state == ElementState::Pressed
                            && *button == MouseButton::Left
                            && window_id == engine.main_window_id
                        {
                            left_mb_down = true;
                        }
                        if *state == ElementState::Released
                            && *button == MouseButton::Left
                            && window_id == engine.main_window_id
                        {
                            left_mb_down = false;
                        }
                    }
                    WindowEvent::KeyboardInput { input, .. } => {
                        if input.virtual_keycode.is_none() {
                            return;
                        }
                        if input.virtual_keycode.unwrap() == VirtualKeyCode::Escape {
                            *cf = ControlFlow::Exit;
                        }
                        if input.virtual_keycode.unwrap() == VirtualKeyCode::R {
                            push_constants_pixel.pass = 0;
                            reset_next = true;
                        }
                        println!("{:?}", input);
                    }
                    _ => {}
                },
                _ => {}
            }
            engine.handle_refresh(event, cf);
        }));
}

fn get_pixel_command_buffer<Pc>(
    engine: &mut Engine,
    compute_pipeline_pixel: &Arc<ComputePipeline>,
    push_constants_pixel: Pc,
) -> Arc<PrimaryAutoCommandBuffer>
where
    Pc: BufferContents,
{
    let descriptor_set_pixel = engine.create_descriptor_set(
        compute_pipeline_pixel.clone(),
        [WriteDescriptorSet::image_view(4, engine.image_view.clone())],
    );

    Arc::new(engine.create_command_buffer(
        descriptor_set_pixel,
        compute_pipeline_pixel.clone(),
        [128, 128, 1],
        push_constants_pixel,
        CommandBufferUsage::OneTimeSubmit,
    ))
}

fn get_object_buffer_descriptor(
    engine: &mut Engine,
    compute_pipeline_object: &Arc<ComputePipeline>,
    attractor_objects: Vec<AttractorObject>,
) -> Arc<PersistentDescriptorSet> {
    let object_buffer = engine.create_buffer_from_iter(
        attractor_objects,
        BufferUsage::STORAGE_BUFFER,
        MemoryUsage::Upload,
    );

    engine.create_descriptor_set(
        compute_pipeline_object.clone(),
        [
            WriteDescriptorSet::buffer(1, object_buffer),
            WriteDescriptorSet::image_view(4, engine.image_view.clone()),
        ],
    )
}

fn add_ranged_slider<Num: emath::Numeric>(
    value: &mut Num,
    range: std::ops::RangeInclusive<Num>,
) -> Slider {
    Slider::new(value, range)
        .step_by(0.0001)
        .fixed_decimals(3)
        .smart_aim(false)
        .drag_value_speed(0.05)
        .text("d")
}

fn generate_random_objects(mul: f32, count: usize) -> Vec<AttractorObject> {
    let mut rng: ThreadRng = ThreadRng::default();

    let mut attractor_objects: Vec<AttractorObject> = Vec::with_capacity(count);

    for _ in 0..count {
        attractor_objects.push(AttractorObject {
            position: [
                (rng.gen::<f32>() - 0.5) * mul,
                (rng.gen::<f32>() - 0.5) * mul,
                (rng.gen::<f32>() - 0.5) * mul,
                0.0,
            ],
        });
    }

    attractor_objects
}

pub fn color_edit_button_rgb4(ui: &mut egui::Ui, rgb: &mut [f32; 4]) -> Response {
    let mut rgba = egui::Rgba::from_rgb(
        linear_from_gamma(rgb[0]),
        linear_from_gamma(rgb[1]),
        linear_from_gamma(rgb[2]));
    let response = egui::color_picker::color_edit_button_rgba(
        ui,
        &mut rgba,
        Alpha::Opaque,
    );
    let digits = 100000.0;
    rgb[0] = (gamma_from_linear(rgba[0]) * digits).round() / digits;
    rgb[1] = (gamma_from_linear(rgba[1]) * digits).round() / digits;
    rgb[2] = (gamma_from_linear(rgba[2]) * digits).round() / digits;
    response
}
