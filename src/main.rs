mod vulkan_engine;

use egui_winit_vulkano::egui;
use egui_winit_vulkano::egui::{ScrollArea, Slider, TextEdit, TextStyle};
use rand::prelude::ThreadRng;
use rand::Rng;
use std::sync::Arc;
use std::time;

use vulkano::buffer::{BufferContents, BufferUsage};
use vulkano::command_buffer::CommandBufferUsage;

use vulkano::descriptor_set::WriteDescriptorSet;

use vulkano::memory::allocator::MemoryUsage;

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

    #[repr(i32)]
    enum AttractorFunction {
        Lorentz = 0,
        Clifford = 1,
        Dream = 2,
    }

    struct Config {
        dt: f32,
        mix_pixel: f32,
        mix_object: f32,
        count: u32,
        iterations: i32,
        function: AttractorFunction,
        abcd: [f32; 4],
        background_color: [f32; 4],
        particle_color: [f32; 4],
    }

    const BLUEISH: [f32; 4] = [209.0 / 255.0, 227.0 / 255.0, 1.0, 1.0];
    const WHITE: [f32; 4] = [1.0; 4];
    const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
    const REDISH: [f32; 4] = [200.0 / 255.0, 9.0 / 255.0, 9.0 / 255.0, 1.0];

    const SMALL_CONFIG: Config = Config {
        dt: 0.1,
        mix_pixel: 0.05,
        mix_object: 0.99,
        count: 5000,
        iterations: 100,
        function: AttractorFunction::Lorentz,
        abcd: [10.0, 28.0, 2.667, 0.0],
        background_color: BLUEISH,
        particle_color: BLACK,
    };

    const LARGE_CONFIG: Config = Config {
        dt: 1.5,
        mix_pixel: 0.15,
        mix_object: 0.99,
        count: 100_000,
        iterations: 10,
        function: AttractorFunction::Lorentz,
        abcd: [10.0, 28.0, 2.667, 0.0],
        background_color: BLUEISH,
        particle_color: BLACK,
    };

    const CLIFFORD_CONFIG: Config = Config {
        dt: 0.3,
        mix_pixel: 0.02,
        mix_object: 0.999,
        count: 100_000,
        iterations: 30,
        function: AttractorFunction::Clifford,
        abcd: [-1.7, 1.8, -1.9, -0.4],
        background_color: BLUEISH,
        particle_color: REDISH,
    };

    const DREAM_CONFIG: Config = Config {
        dt: 0.3,
        mix_pixel: 0.15,
        mix_object: 0.99,
        count: 100_000,
        iterations: 30,
        function: AttractorFunction::Dream,
        abcd: [-2.8276, 1.2813, 1.9655, 0.597],
        background_color: BLACK,
        particle_color: WHITE,
    };

    const CURRENT_CONFIG: Config = SMALL_CONFIG;

    let mut push_constants_object = cs_o::PushConstants {
        dt: CURRENT_CONFIG.dt,
        mix: CURRENT_CONFIG.mix_object,
        mouse_movement: [0.0, 0.0],
        screen_size: [1024, 1024],
        iterations: CURRENT_CONFIG.iterations,
        attractor_function: CURRENT_CONFIG.function as i32,
        abcd: CURRENT_CONFIG.abcd,
        background_color: CURRENT_CONFIG.background_color,
        particle_color: CURRENT_CONFIG.particle_color,
    };
    let mut push_constants_pixel = cs_p::PushConstants {
        background_color: CURRENT_CONFIG.background_color,
        _pass: 0_i32,
        mix: CURRENT_CONFIG.mix_pixel,
    };

    let mul: f32 = 1.0;

    const ATTRACTOR_COUNT: usize = CURRENT_CONFIG.count as usize;
    let attractor_objects: Vec<AttractorObject> = generate_random_objects(1.0, ATTRACTOR_COUNT);
    let object_buffer = engine.create_buffer_from_iter(
        attractor_objects,
        BufferUsage::STORAGE_BUFFER,
        MemoryUsage::Upload,
    );

    let mut descriptor_set_object = engine.create_descriptor_set(
        compute_pipeline_object.clone(),
        [
            WriteDescriptorSet::buffer(1, object_buffer),
            WriteDescriptorSet::image_view(4, engine.image_view.clone()),
        ],
    );
    let descriptor_set_pixel = engine.create_descriptor_set(
        compute_pipeline_pixel.clone(),
        [WriteDescriptorSet::image_view(4, engine.image_view.clone())],
    );

    let pixel_command_buffer = Arc::new(engine.create_command_buffer(
        descriptor_set_pixel.clone(),
        compute_pipeline_pixel.clone(),
        [128, 128, 1],
        push_constants_pixel,
        CommandBufferUsage::OneTimeSubmit,
    ));

    engine.dispatch(pixel_command_buffer).wait(None).unwrap();

    push_constants_pixel._pass += 1;
    let pixel_command_buffer = Arc::new(engine.create_command_buffer(
        descriptor_set_pixel,
        compute_pipeline_pixel,
        [128, 128, 1],
        push_constants_pixel,
        CommandBufferUsage::MultipleSubmit,
    ));

    let mut last_time = time::Instant::now();

    let mut particle_color: [f32; 3] = [
        push_constants_object.particle_color[0],
        push_constants_object.particle_color[1],
        push_constants_object.particle_color[2],
    ];
    let mut left_mb_down = false;
    let mut reset_on_mod = false;
    let mut slider_range = 30.0;

    engine.event_loop.take().unwrap().run(move |event, _, cf| {
        match event {
            Event::RedrawEventsCleared => {
                engine.egui.immediate_ui(|gui| {
                    let ctx = gui.context();

                    egui::CentralPanel::default().show(&ctx, |ui| {
                        let mut code: &str = "text";
                        ui.vertical_centered(|ui| {
                            ScrollArea::vertical().id_source("source").show(ui, |ui| {
                                ui.add(TextEdit::multiline(&mut code).font(TextStyle::Monospace));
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
                                ui.add(
                                    Slider::new(
                                        &mut push_constants_object.abcd[0],
                                        -slider_range..=slider_range,
                                    )
                                    .step_by(0.0001)
                                    .fixed_decimals(3)
                                    .smart_aim(false)
                                    .drag_value_speed(0.05)
                                    .text("a"),
                                );
                                ui.add(
                                    Slider::new(
                                        &mut push_constants_object.abcd[1],
                                        -slider_range..=slider_range,
                                    )
                                    .step_by(0.0001)
                                    .fixed_decimals(3)
                                    .smart_aim(false)
                                    .drag_value_speed(0.05)
                                    .text("b"),
                                );
                                ui.add(
                                    Slider::new(
                                        &mut push_constants_object.abcd[2],
                                        -slider_range..=slider_range,
                                    )
                                    .step_by(0.0001)
                                    .fixed_decimals(3)
                                    .smart_aim(false)
                                    .drag_value_speed(0.05)
                                    .text("c"),
                                );
                                ui.add(
                                    Slider::new(
                                        &mut push_constants_object.abcd[3],
                                        -slider_range..=slider_range,
                                    )
                                    .step_by(0.0001)
                                    .fixed_decimals(3)
                                    .smart_aim(false)
                                    .drag_value_speed(0.05)
                                    .text("d"),
                                );
                                ui.add(
                                    Slider::new(&mut slider_range, 0.01..=30.0)
                                        .step_by(0.0001)
                                        .fixed_decimals(3)
                                        .smart_aim(false)
                                        .drag_value_speed(0.05)
                                        .text("range"),
                                );
                                ui.add(
                                    Slider::new(&mut push_constants_object.iterations, 1..=30)
                                        // .step_by(0.0001)
                                        // .fixed_decimals(3)
                                        // .smart_aim(false)
                                        // .drag_value_speed(0.05)
                                        .text("iterations"),
                                );
                                ui.add(egui::Checkbox::new(
                                    &mut reset_on_mod,
                                    "Reset on modification",
                                ));
                                egui::color_picker::color_edit_button_rgb(ui, &mut particle_color);
                            })
                        });
                        push_constants_object.particle_color[0] = particle_color[0];
                        push_constants_object.particle_color[1] = particle_color[1];
                        push_constants_object.particle_color[2] = particle_color[2];
                    });
                });

                if reset_on_mod {
                    let attractor_objects = generate_random_objects(mul, ATTRACTOR_COUNT);

                    let object_buffer = engine.create_buffer_from_iter(
                        attractor_objects,
                        BufferUsage::STORAGE_BUFFER,
                        MemoryUsage::Upload,
                    );

                    descriptor_set_object = engine.create_descriptor_set(
                        compute_pipeline_object.clone(),
                        [
                            WriteDescriptorSet::buffer(1, object_buffer),
                            WriteDescriptorSet::image_view(4, engine.image_view.clone()),
                        ],
                    );
                }

                let object_command_buffer = Arc::new(engine.create_command_buffer(
                    descriptor_set_object.clone(),
                    compute_pipeline_object.clone(),
                    [ATTRACTOR_COUNT as u32, 1, 1],
                    push_constants_object,
                    CommandBufferUsage::OneTimeSubmit,
                ));

                engine.dispatch(object_command_buffer).wait(None).unwrap();

                engine
                    .dispatch(pixel_command_buffer.clone())
                    .wait(None)
                    .unwrap();

                println!(
                    "Time ms: {}",
                    (time::Instant::now() - last_time).as_millis()
                );

                last_time = time::Instant::now();

                push_constants_pixel._pass += 1;
                push_constants_object.mouse_movement[0] = 0.0;
                push_constants_object.mouse_movement[1] = 0.0;
            }
            Event::DeviceEvent {
                event: DeviceEvent::MouseMotion { delta },
                ..
            } => {
                // if let  = event {
                let (x, y) = delta;
                if left_mb_down {
                    push_constants_object.mouse_movement[0] = x as f32;
                    push_constants_object.mouse_movement[1] = y as f32;
                }
                // }
            }
            Event::WindowEvent {
                ref event,
                window_id,
            } => {
                if window_id == engine.main_window_id {
                    match event {
                        WindowEvent::MouseInput { state, button, .. } => {
                            if *state == ElementState::Pressed && *button == MouseButton::Left {
                                left_mb_down = true;
                            }
                            if *state == ElementState::Released && *button == MouseButton::Left {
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
                            println!("{:?}", input);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        engine.handle_refresh(event, cf);
    });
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
