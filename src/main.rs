mod configs;
mod vulkan_engine;

use closure::closure;
use egui_winit_vulkano::egui;
use egui_winit_vulkano::egui::{emath, ScrollArea, Slider};
use rand::prelude::ThreadRng;
use rand::Rng;
use std::sync::Arc;
use std::time;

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

    let mut selected_config: Config = *ALL_CONFIGS.first().expect("Config list empty");
    let mut left_mb_down = false;
    let mut reset_on_mod = false;
    let mut reset_next = false;
    let mut slider_range = 30.0;
    let mut mul: f32 = 1.0;
    let mut animated_values: [f32; 4] = [0.0; 4];
    let mut attractor_count: usize = selected_config.count as usize;
    let mut new_attractor_count = attractor_count;

    apply_config_object!(push_constants_object, selected_config);
    apply_config_pixel!(push_constants_pixel, selected_config);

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
                        egui::CentralPanel::default().show(&ctx, |ui| {
                            ui.vertical_centered(|ui| {
                                ScrollArea::vertical().id_source("source").show(ui, |ui| {
                                    ui.spacing_mut().slider_width = 300.0;
                                    ui.add(
                                        Slider::new(&mut push_constants_object.dt, 0.0..=5.0)
                                            .step_by(0.0001)
                                            .fixed_decimals(3)
                                            .smart_aim(false)
                                            .drag_value_speed(0.05)
                                            .text("dT")
                                            .suffix("s"),
                                    );
                                    for (i, val) in
                                        push_constants_object.abcd.iter_mut().enumerate()
                                    {
                                        ui.add(
                                            add_ranged_slider(val, -slider_range..=slider_range)
                                                .text(String::from("abcd".chars().nth(i).unwrap())),
                                        );
                                    }
                                    for (i, val) in animated_values.iter_mut().enumerate() {
                                        ui.add(
                                            add_ranged_slider(val, -0.01..=0.01)
                                                .fixed_decimals(5)
                                                .step_by(0.00001)
                                                .text(String::from("abcd".chars().nth(i).unwrap())),
                                        );
                                    }
                                    configs.iter().for_each(|c| {
                                        if ui
                                            .add(egui::widgets::SelectableLabel::new(
                                                selected_config == *c,
                                                c.name,
                                            ))
                                            .clicked()
                                        {
                                            selected_config = *c;
                                            apply_config_object!(
                                                push_constants_object,
                                                selected_config
                                            );
                                            apply_config_pixel!(
                                                push_constants_pixel,
                                                selected_config
                                            );
                                            push_constants_pixel.pass = 0;
                                            new_attractor_count = selected_config.count as usize;
                                            reset_next = true;
                                        }
                                    });
                                    ui.add(
                                        Slider::new(&mut slider_range, 0.01..=50.0).text("range"),
                                    );
                                    ui.add(
                                        Slider::new(&mut push_constants_object.iterations, 1..=500)
                                            .text("iterations"),
                                    );
                                    ui.add(
                                        Slider::new(&mut push_constants_pixel.mix, 0.0..=0.5)
                                            .text("mix pixel"),
                                    );
                                    ui.add(
                                        Slider::new(&mut push_constants_object.mix, 0.9..=0.9999)
                                            .text("mix object"),
                                    );
                                    ui.add(Slider::new(&mut mul, 0.0..=100.0).text("multiplier"));
                                    ui.add(
                                        Slider::new(&mut new_attractor_count, 1..=1_000_000)
                                            .text("count"),
                                    );
                                    ui.add(egui::Checkbox::new(
                                        &mut reset_on_mod,
                                        "Reset on modification",
                                    ));
                                    color_edit_button_rgb4(
                                        ui,
                                        &mut push_constants_object.particle_color,
                                    );
                                    color_edit_button_rgb4(
                                        ui,
                                        &mut push_constants_object.background_color,
                                    );
                                })
                            });
                            push_constants_pixel.background_color[..4]
                                .clone_from_slice(&push_constants_object.background_color);
                        });
                    });

                    for (i, val) in animated_values.iter().enumerate() {
                        push_constants_object.abcd[i] += val;
                    }

                    if reset_on_mod || reset_next {
                        reset_next = false;
                        attractor_count = new_attractor_count;
                        let attractor_objects = generate_random_objects(mul, attractor_count);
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

                    println!(
                        "Time ms: {}",
                        (time::Instant::now() - last_time).as_millis()
                    );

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

pub fn color_edit_button_rgb4(ui: &mut egui::Ui, rgb: &mut [f32; 4]) -> egui::Response {
    let mut rgba = egui::Rgba::from_rgb(rgb[0], rgb[1], rgb[2]);
    let response = egui::color_picker::color_edit_button_rgba(
        ui,
        &mut rgba,
        egui::color_picker::Alpha::Opaque,
    );
    rgb[0] = rgba[0];
    rgb[1] = rgba[1];
    rgb[2] = rgba[2];
    response
}
