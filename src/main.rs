mod configs;
mod vulkan_engine;

use egui_winit_vulkano::egui::color_picker::Alpha;
use egui_winit_vulkano::egui::ecolor::{gamma_from_linear, linear_from_gamma};
use egui_winit_vulkano::egui::{emath, Response, ScrollArea, Slider, WidgetText};
use egui_winit_vulkano::{egui, Gui};
use rand::prelude::ThreadRng;
use rand::Rng;
use std::sync::Arc;
use std::time::Instant;

use vulkano::buffer::{BufferContents, BufferUsage};
use vulkano::command_buffer::{CommandBufferUsage, PrimaryAutoCommandBuffer};

use vulkano::descriptor_set::{PersistentDescriptorSet, WriteDescriptorSet};
use vulkano::image::view::ImageView;
use vulkano::image::{ImageDimensions, StorageImage};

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
    slider_range: f32,
}

fn generate_ui(
    egui: &mut Gui,
    gui_config: &mut GuiConfigs,
    available_configs: Vec<Config>,
    last_time: &mut Instant,
) {
    let frametime = (Instant::now() - *last_time).as_millis();

    *last_time = Instant::now();

    egui.immediate_ui(|gui| {
        let ctx = gui.context();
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
                    ui.separator();
                    ui.label(WidgetText::from("Function variables".to_string()));
                    for (i, val) in gui_config.selected_config.abcd.iter_mut().enumerate() {
                        ui.add(
                            add_ranged_slider(
                                val,
                                -gui_config.slider_range..=gui_config.slider_range,
                            )
                            .text(String::from("abcd".chars().nth(i).unwrap())),
                        );
                    }
                    ui.separator();
                    ui.label(WidgetText::from("Animation".to_string()));
                    for (i, val) in gui_config
                        .selected_config
                        .abcd_animation
                        .iter_mut()
                        .enumerate()
                    {
                        if i == 4 {
                            break;
                        }
                        ui.add(
                            add_ranged_slider(val, -0.01..=0.01)
                                .fixed_decimals(5)
                                .step_by(0.00001)
                                .text(String::from("abcd".chars().nth(i).unwrap())),
                        );
                    }
                    ui.add(
                        add_ranged_slider(
                            &mut gui_config.selected_config.abcd_animation[4],
                            -5.0..=5.0,
                        )
                        .step_by(0.000001)
                        .drag_value_speed(0.1)
                        .fixed_decimals(5)
                        .smart_aim(false)
                        .text(String::from("Multiplier")),
                    );
                    ui.separator();
                    ui.label(WidgetText::from("Configurations".to_string()));
                    ui.horizontal_wrapped(|ui| {
                        available_configs.iter().for_each(|c| {
                            if ui
                                .add(egui::widgets::SelectableLabel::new(
                                    gui_config.selected_config.name == *c.name,
                                    c.clone().name,
                                ))
                                .clicked()
                            {
                                gui_config.selected_config = c.clone();
                            }
                        });
                    });
                    ui.separator();
                    ui.add(Slider::new(&mut gui_config.slider_range, 0.01..=50.0).text("range"));
                    ui.add(
                        Slider::new(&mut gui_config.selected_config.iterations, 1..=500)
                            .text("iterations"),
                    );
                    ui.separator();
                    ui.add(
                        Slider::new(&mut gui_config.selected_config.mix_pixel, 0.0..=0.5)
                            .text("mix pixel"),
                    );
                    ui.add(
                        Slider::new(&mut gui_config.selected_config.mix_object, 0.9..=0.9999)
                            .text("mix object"),
                    );
                    ui.separator();
                    ui.label(WidgetText::from("Stops".to_string()));
                    for (i, val) in gui_config.selected_config.stops.iter_mut().enumerate() {
                        ui.add(add_ranged_slider(val, 0.0..=1.0).text(format!("{}", i + 1)));
                    }
                    ui.separator();
                    ui.add(
                        Slider::new(&mut gui_config.selected_config.mul, 0.0..=100.0)
                            .text("multiplier"),
                    );
                    ui.add(
                        Slider::new(&mut gui_config.selected_config.count, 1..=1_000_000)
                            .text("count"),
                    );
                    ui.separator();
                    ui.add(egui::Checkbox::new(
                        &mut gui_config.selected_config.reset_every_frame,
                        "Reset after drawing",
                    ));
                    ui.separator();
                    ui.horizontal(|ui| {
                        color_edit_button_rgb4(ui, &mut gui_config.selected_config.particle_color);
                        color_edit_button_rgb4(ui, &mut gui_config.selected_config.mid_color);
                        color_edit_button_rgb4(
                            ui,
                            &mut gui_config.selected_config.background_color,
                        );
                    });
                    ui.label(WidgetText::from(format!("Frametime: {} ms", frametime)))
                })
            });
        });
    });
    let time_multiplier = (frametime as f32) / (1000.0 / 60.0);
    for i in 0..4 {
        gui_config.selected_config.abcd[i] += gui_config.selected_config.abcd_animation[i]
            * time_multiplier
            * gui_config.selected_config.abcd_animation[4];
    }
}

fn get_pixel_command_buffer<Pc>(
    engine: &mut Engine,
    compute_pipeline_pixel: &Arc<ComputePipeline>,
    push_constants_pixel: Pc,
    temp_image_view: Arc<ImageView<StorageImage>>,
) -> Arc<PrimaryAutoCommandBuffer>
where
    Pc: BufferContents,
{
    let descriptor_set_pixel = engine.create_descriptor_set(
        compute_pipeline_pixel.clone(),
        [WriteDescriptorSet::image_view(5, temp_image_view)],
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
    temp_image_view: Arc<ImageView<StorageImage>>,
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
            WriteDescriptorSet::image_view(5, temp_image_view),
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

fn color_edit_button_rgb4(ui: &mut egui::Ui, rgb: &mut [f32; 4]) -> Response {
    let mut rgba = egui::Rgba::from_rgb(
        linear_from_gamma(rgb[0]),
        linear_from_gamma(rgb[1]),
        linear_from_gamma(rgb[2]),
    );
    let response = egui::color_picker::color_edit_button_rgba(ui, &mut rgba, Alpha::Opaque);
    let digits = 100000.0;
    rgb[0] = (gamma_from_linear(rgba[0]) * digits).round() / digits;
    rgb[1] = (gamma_from_linear(rgba[1]) * digits).round() / digits;
    rgb[2] = (gamma_from_linear(rgba[2]) * digits).round() / digits;
    response
}

fn generate_object_buffer(
    engine: &mut Engine,
    compute_pipeline_object: &Arc<ComputePipeline>,
    mul: f32,
    count: usize,
    temp_image_view: Arc<ImageView<StorageImage>>,
) -> Arc<PersistentDescriptorSet> {
    let attractor_objects = generate_random_objects(mul, count);
    get_object_buffer_descriptor(
        engine,
        compute_pipeline_object,
        attractor_objects,
        temp_image_view,
    )
}

fn dispatch_object<Pc>(
    engine: &mut Engine,
    compute_pipeline_object: Arc<ComputePipeline>,
    push_constants_object: Pc,
    attractor_count: usize,
    descriptor_set_object: Arc<PersistentDescriptorSet>,
) where
    Pc: BufferContents,
{
    let object_command_buffer = Arc::new(engine.create_command_buffer(
        descriptor_set_object,
        compute_pipeline_object,
        [attractor_count as u32, 1, 1],
        push_constants_object,
        CommandBufferUsage::OneTimeSubmit,
    ));
    engine.dispatch(object_command_buffer).wait(None).unwrap();
}

fn dispatch_pixel<Pc>(
    engine: &mut Engine,
    compute_pipeline_pixel: &Arc<ComputePipeline>,
    push_constants_pixel: Pc,
    temp_image_view: Arc<ImageView<StorageImage>>,
) where
    Pc: BufferContents,
{
    let pixel_command_buffer = get_pixel_command_buffer(
        engine,
        compute_pipeline_pixel,
        push_constants_pixel,
        temp_image_view,
    );
    engine.dispatch(pixel_command_buffer).wait(None).unwrap();
}

fn dispatch_post<Pc>(
    engine: &mut Engine,
    compute_pipeline_post: &Arc<ComputePipeline>,
    push_constants_pixel: Pc,
    temp_image_view: Arc<ImageView<StorageImage>>,
) where
    Pc: BufferContents,
{
    let descriptor_set_pixel = engine.create_descriptor_set(
        compute_pipeline_post.clone(),
        [
            WriteDescriptorSet::image_view(4, engine.image_view.clone()),
            WriteDescriptorSet::image_view(5, temp_image_view),
        ],
    );

    let pixel_command_buffer = Arc::new(engine.create_command_buffer(
        descriptor_set_pixel,
        compute_pipeline_post.clone(),
        [128, 128, 1],
        push_constants_pixel,
        CommandBufferUsage::OneTimeSubmit,
    ));

    engine.dispatch(pixel_command_buffer).wait(None).unwrap();
}

#[allow(dead_code)]
fn main() {
    let configs = serde_yaml::from_str::<ConfigFile>(include_str!("configs.yaml"))
        .expect("Failed to parse YAML.")
        .configs;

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

    mod cs_post {
        vulkano_shaders::shader! {
            ty: "compute",
            path: "attractors_post.comp"
        }
    }

    let compute_pipeline_object = engine.create_pipeline(
        cs_o::load(engine.device.clone()).expect("failed to create shader module"),
    );
    let compute_pipeline_pixel = engine.create_pipeline(
        cs_p::load(engine.device.clone()).expect("failed to create shader module"),
    );
    let compute_pipeline_post = engine.create_pipeline(
        cs_post::load(engine.device.clone()).expect("failed to create shader module"),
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

    let mut push_constants_post = cs_post::PushConstants {
        background_color: [0.0, 0.0, 0.0, 0.0],
        mid_color: [0.0, 0.0, 0.0, 0.0],
        particle_color: [0.0, 0.0, 0.0, 0.0],
        pass: 0_i32.into(),
        stops: [0.0, 0.0, 1.0],
    };

    let temp_image = StorageImage::new(
        &engine.memory_allocator,
        ImageDimensions::Dim2d {
            width: 1024,
            height: 1024,
            array_layers: 1, // images can be arrays of layers
        },
        vulkano::format::Format::R32G32B32A32_SFLOAT,
        Some(engine.queue.queue_family_index()),
    )
    .unwrap();
    let temp_image_view = ImageView::new_default(temp_image).unwrap();

    let mut selected_config: Config = configs.last().expect("Config list empty").clone();

    let mut left_mb_down = false;
    let mut reset_next = false;
    let mut attractor_count: usize = selected_config.count as usize;
    apply_config_object!(push_constants_object, selected_config);
    apply_config_pixel!(push_constants_pixel, selected_config);
    apply_config_post!(push_constants_post, selected_config);

    let mut gui_config: GuiConfigs = GuiConfigs {
        selected_config: selected_config.clone(),
        slider_range: 50.0,
    };

    let attractor_objects: Vec<AttractorObject> =
        generate_random_objects(selected_config.mul, attractor_count);
    let mut descriptor_set_object = get_object_buffer_descriptor(
        &mut engine,
        &compute_pipeline_object,
        attractor_objects,
        temp_image_view.clone(),
    );

    dispatch_pixel(
        &mut engine,
        &compute_pipeline_pixel,
        push_constants_pixel,
        temp_image_view.clone(),
    );
    dispatch_post(
        &mut engine,
        &compute_pipeline_post,
        push_constants_post,
        temp_image_view.clone(),
    );
    push_constants_pixel.pass += 1;

    let mut last_time = Instant::now();
    engine.event_loop.take().unwrap().run(move |event, _, cf| {
        match event {
            Event::DeviceEvent {
                event: DeviceEvent::MouseMotion { delta },
                ..
            } => {
                if left_mb_down {
                    push_constants_object.mouse_movement[0] =
                        if left_mb_down { delta.0 as f32 } else { 0.0 };
                    push_constants_object.mouse_movement[1] =
                        if left_mb_down { delta.1 as f32 } else { 0.0 };
                }
            }
            Event::WindowEvent {
                ref event,
                window_id,
            } => match event {
                WindowEvent::MouseInput { state, button, .. } => {
                    if *button == MouseButton::Left && window_id == engine.main_window_id {
                        left_mb_down = *state == ElementState::Pressed;
                    }
                }
                WindowEvent::KeyboardInput { input, .. } => match input.virtual_keycode {
                    Some(VirtualKeyCode::Escape) => *cf = ControlFlow::Exit,
                    Some(VirtualKeyCode::R) => {
                        push_constants_pixel.pass = 0;
                        reset_next = true;
                    }
                    _ => {}
                },
                _ => {}
            },
            Event::RedrawEventsCleared => {
                generate_ui(
                    &mut engine.egui,
                    &mut gui_config,
                    configs.to_vec(),
                    &mut last_time,
                );

                apply_config_object!(push_constants_object, gui_config.selected_config);
                apply_config_pixel!(push_constants_pixel, gui_config.selected_config);
                apply_config_post!(push_constants_post, gui_config.selected_config);

                if selected_config.name != gui_config.selected_config.name {
                    push_constants_pixel.pass = 0;
                }
                if gui_config.selected_config.reset_every_frame
                    || reset_next
                    || selected_config.name != gui_config.selected_config.name
                {
                    selected_config = gui_config.selected_config.clone();
                    reset_next = false;
                    attractor_count = selected_config.count as usize;
                    descriptor_set_object = generate_object_buffer(
                        &mut engine,
                        &compute_pipeline_object,
                        selected_config.mul,
                        attractor_count,
                        temp_image_view.clone(),
                    );
                }

                dispatch_object(
                    &mut engine,
                    compute_pipeline_object.clone(),
                    push_constants_object,
                    attractor_count,
                    descriptor_set_object.clone(),
                );

                dispatch_pixel(
                    &mut engine,
                    &compute_pipeline_pixel,
                    push_constants_pixel,
                    temp_image_view.clone(),
                );

                dispatch_post(
                    &mut engine,
                    &compute_pipeline_post,
                    push_constants_post,
                    temp_image_view.clone(),
                );

                push_constants_pixel.pass = 1;
                push_constants_object.mouse_movement[0] = 0.0;
                push_constants_object.mouse_movement[1] = 0.0;
            }
            _ => {}
        }
        engine.handle_refresh(event, cf);
    });
}
