mod vulkan_engine;

use egui_winit_vulkano::egui::{ScrollArea, Slider, TextEdit, TextStyle};
use egui_winit_vulkano::{egui, Gui, GuiConfig};
use rand::prelude::ThreadRng;
use rand::Rng;
use std::sync::Arc;
use std::time;

use vulkano::buffer::{Buffer, BufferContents, BufferCreateInfo, BufferUsage, Subbuffer};
use vulkano::command_buffer::allocator::{
    StandardCommandBufferAllocator, StandardCommandBufferAllocatorCreateInfo,
};
use vulkano::command_buffer::{
    AutoCommandBufferBuilder, CommandBufferExecFuture, CommandBufferUsage,
    PrimaryAutoCommandBuffer, PrimaryCommandBufferAbstract,
};
use vulkano::command_buffer::{RenderPassBeginInfo, SubpassContents};
use vulkano::descriptor_set::allocator::{
    StandardDescriptorSetAlloc, StandardDescriptorSetAllocator,
};
use vulkano::descriptor_set::{PersistentDescriptorSet, WriteDescriptorSet};
use vulkano::device::physical::PhysicalDeviceType;
use vulkano::device::{Device, Queue};
use vulkano::image::view::ImageView;
use vulkano::image::SwapchainImage;
use vulkano::image::{ImageDimensions, ImageUsage, StorageImage};
use vulkano::memory::allocator::{AllocationCreateInfo, MemoryUsage, StandardMemoryAllocator};
use vulkano::pipeline::graphics::input_assembly::{InputAssemblyState, PrimitiveTopology};
use vulkano::pipeline::graphics::vertex_input::Vertex;
use vulkano::pipeline::graphics::vertex_input::VertexDefinition;
use vulkano::pipeline::graphics::viewport::{Viewport, ViewportState};
use vulkano::pipeline::GraphicsPipeline;
use vulkano::pipeline::{ComputePipeline, Pipeline, PipelineBindPoint};
use vulkano::render_pass::RenderPass;
use vulkano::render_pass::Subpass;
use vulkano::render_pass::{Framebuffer, FramebufferCreateInfo};
use vulkano::sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo};
use vulkano::shader::ShaderModule;
use vulkano::swapchain::{
    acquire_next_image, AcquireError, Surface, Swapchain, SwapchainCreateInfo,
    SwapchainCreationError, SwapchainPresentInfo,
};
use vulkano::sync;
use vulkano::sync::future::{FenceSignalFuture, NowFuture};
use vulkano::sync::{FlushError, GpuFuture};
use vulkano_util::context::{VulkanoConfig, VulkanoContext};
use vulkano_util::window::{VulkanoWindows, WindowDescriptor};
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, ElementState, Event, MouseButton, VirtualKeyCode, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

#[derive(BufferContents, Vertex)]
#[repr(C)]
struct MyVertex {
    #[format(R32G32_SFLOAT)]
    position: [f32; 2],
}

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
struct Engine {
    device: Arc<Device>,
    memory_allocator: StandardMemoryAllocator,
    queue: Arc<Queue>,
    descriptor_set_allocator: StandardDescriptorSetAllocator,
    command_buffer_allocator: StandardCommandBufferAllocator,
    surface: Arc<Surface>,
    event_loop: Option<EventLoop<()>>,
    swapchain: Arc<Swapchain>,
    swapchain_images: Vec<Arc<SwapchainImage>>,
    framebuffers: Vec<Arc<Framebuffer>>,
    graphics_pipeline: Arc<GraphicsPipeline>,
    vertex_buffer: Subbuffer<[MyVertex]>,
    render_pass: Arc<RenderPass>,
    viewport: Viewport,
    set: Arc<PersistentDescriptorSet>,
    previous_frame_end: Option<Box<dyn GpuFuture>>,
    image: Arc<StorageImage>,
    image_view: Arc<ImageView<StorageImage>>,
    recreate_swapchain: bool,
    dimensions: PhysicalSize<u32>,
    egui: Gui,
    egui_windows: VulkanoWindows,
    main_window_id: WindowId,
}

#[allow(dead_code)]
impl Engine {
    fn new() -> Engine {
        use vulkano::instance::{Instance, InstanceCreateInfo};
        use vulkano::VulkanLibrary;

        let library = VulkanLibrary::new().expect("no local Vulkan library/DLL");
        let required_extensions = vulkano_win::required_extensions(&library);
        let instance = Instance::new(
            library,
            InstanceCreateInfo {
                enumerate_portability: true,
                enabled_extensions: required_extensions,
                ..Default::default()
            },
        )
        .expect("failed to create instance");

        let physical_devices = instance
            .enumerate_physical_devices()
            .expect("could not enumerate devices")
            .peekable();

        use vulkano_win::VkSurfaceBuild;
        use winit::window::WindowBuilder;

        let event_loop = EventLoop::new(); // ignore this for now
        let surface = WindowBuilder::new()
            .with_inner_size(PhysicalSize::new(1024, 1024))
            .build_vk_surface(&event_loop, instance.clone())
            .unwrap();

        use vulkano::device::DeviceExtensions;

        let device_extensions = DeviceExtensions {
            khr_swapchain: true,
            ..DeviceExtensions::empty()
        };

        let (physical_device, queue_family_index) = physical_devices
            .filter(|p| p.supported_extensions().contains(&device_extensions))
            .filter_map(|p| {
                p.queue_family_properties()
                    .iter()
                    .enumerate()
                    // Find the first first queue family that is suitable.
                    // If none is found, `None` is returned to `filter_map`,
                    // which disqualifies this physical device.
                    .position(|(i, q)| {
                        q.queue_flags.contains(QueueFlags::GRAPHICS)
                            && p.surface_support(i as u32, &surface).unwrap_or(false)
                    })
                    .map(|q| (p, q as u32))
            })
            .min_by_key(|(p, _)| match p.properties().device_type {
                PhysicalDeviceType::DiscreteGpu => 0,
                PhysicalDeviceType::IntegratedGpu => 1,
                PhysicalDeviceType::VirtualGpu => 2,
                PhysicalDeviceType::Cpu => 3,

                _ => 4,
            })
            .expect("no device available");

        for (i, dev) in instance
            .enumerate_physical_devices()
            .expect("could not enumerate devices")
            .enumerate()
        {
            println!("{} - {}", i, dev.properties().device_name);
        }

        for family in physical_device.queue_family_properties() {
            println!(
                "Found a queue family with {:?} queue(s)",
                family.queue_count
            );
            let mut supported_flags: String = "".to_owned();
            let all_flags = [
                QueueFlags::GRAPHICS,
                QueueFlags::COMPUTE,
                QueueFlags::TRANSFER,
                QueueFlags::SPARSE_BINDING,
                QueueFlags::PROTECTED,
                QueueFlags::VIDEO_DECODE,
                QueueFlags::VIDEO_ENCODE,
                QueueFlags::OPTICAL_FLOW,
            ];
            let all_flags_names = [
                "GRAPHICS",
                "COMPUTE",
                "TRANSFER",
                "SPARSE_BINDING",
                "PROTECTED",
                "VIDEO_DECODE",
                "VIDEO_ENCODE",
                "OPTICAL_FLOW",
            ];
            for i in 0..all_flags.len() {
                if family.queue_flags.contains(all_flags[i]) {
                    supported_flags.push_str(all_flags_names[i]);
                    supported_flags.push(' ');
                }
            }
            println!("{}", supported_flags);
        }

        use vulkano::device::QueueFlags;
        use vulkano::device::{DeviceCreateInfo, QueueCreateInfo};

        let (device, mut queues) = Device::new(
            physical_device,
            DeviceCreateInfo {
                // here we pass the desired queue family to use by index
                queue_create_infos: vec![QueueCreateInfo {
                    queue_family_index,
                    ..Default::default()
                }],
                enabled_extensions: device_extensions,
                ..Default::default()
            },
        )
        .expect("failed to create device");

        let queue = queues.next().unwrap();

        let memory_allocator = StandardMemoryAllocator::new_default(device.clone());

        let descriptor_set_allocator = StandardDescriptorSetAllocator::new(device.clone());
        let command_buffer_allocator = StandardCommandBufferAllocator::new(
            device.clone(),
            StandardCommandBufferAllocatorCreateInfo::default(),
        );

        let caps = device
            .physical_device()
            .surface_capabilities(&surface, Default::default())
            .expect("failed to get surface capabilities");

        let window = surface.object().unwrap().downcast_ref::<Window>().unwrap();
        let main_window_id = window.id();
        let dimensions = window.inner_size();
        let composite_alpha = caps.supported_composite_alpha.into_iter().next().unwrap();
        let image_format = Some(
            device
                .physical_device()
                .surface_formats(&surface, Default::default())
                .unwrap()[0]
                .0,
        );

        let (swapchain, swapchainimages) = Swapchain::new(
            device.clone(),
            surface.clone(),
            SwapchainCreateInfo {
                min_image_count: caps.min_image_count + 1, // How many buffers to use in the swapchain
                image_format,
                image_extent: dimensions.into(),
                image_usage: ImageUsage::COLOR_ATTACHMENT, // What the images are going to be used for
                composite_alpha,
                ..Default::default()
            },
        )
        .unwrap();

        let render_pass = vulkano::single_pass_renderpass!(
            device.clone(),
            attachments: {
                color: {
                    load: Clear,
                    store: Store,
                    format: swapchain.image_format(), // set the format the same as the swapchain
                    samples: 1,
                },
            },
            pass: {
                color: [color],
                depth_stencil: {},
            },
        )
        .unwrap();

        let viewport = Viewport {
            origin: [0.0, 0.0],
            dimensions: surface
                .object()
                .unwrap()
                .downcast_ref::<Window>()
                .unwrap()
                .inner_size()
                .into(),
            depth_range: 0.0..1.0,
        };

        mod vs {
            vulkano_shaders::shader! {
                ty: "vertex",
                src: "
            #version 450

            layout(location = 0) in vec2 position;
            layout(location = 0) out vec2 tex_coords;

            void main() {
                gl_Position = vec4(position, 0.0, 1.0);
                tex_coords = (position + vec2(1.0)) / 2;
            }
            "
            }
        }

        mod fs {
            vulkano_shaders::shader! {
                ty: "fragment",
                src: "
            #version 450

            layout(location = 0) in vec2 tex_coords;
            layout(location = 0) out vec4 f_color;

            layout(set = 0, binding = 0) uniform sampler2D tex;

            void main() {
                f_color = texture(tex, tex_coords);
            }"
            }
        }

        let vertices = [
            MyVertex {
                position: [-1.0, -1.0],
            },
            MyVertex {
                position: [-1.0, 1.0],
            },
            MyVertex {
                position: [1.0, -1.0],
            },
            MyVertex {
                position: [1.0, 1.0],
            },
        ];

        let vertex_buffer = Buffer::from_iter(
            &memory_allocator,
            BufferCreateInfo {
                usage: BufferUsage::VERTEX_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                usage: MemoryUsage::Upload,
                ..Default::default()
            },
            vertices,
        )
        .expect("failed to create buffer");

        let vs = vs::load(device.clone()).expect("failed to create shader module");
        let fs = fs::load(device.clone()).expect("failed to create shader module");

        let uploads = AutoCommandBufferBuilder::primary(
            &command_buffer_allocator,
            queue.queue_family_index(),
            CommandBufferUsage::MultipleSubmit,
        )
        .unwrap();

        let image = StorageImage::new(
            &memory_allocator,
            ImageDimensions::Dim2d {
                width: 1024,
                height: 1024,
                array_layers: 1, // images can be arrays of layers
            },
            vulkano::format::Format::R32G32B32A32_SFLOAT,
            Some(queue.queue_family_index()),
        )
        .unwrap();

        let sampler = Sampler::new(
            device.clone(),
            SamplerCreateInfo {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..Default::default()
            },
        )
        .unwrap();
        let image_view = ImageView::new_default(image.clone()).unwrap();

        let graphics_pipeline = Engine::get_graphics_pipeline(
            vs,
            fs,
            render_pass.clone(),
            viewport.clone(),
            device.clone(),
        );

        let framebuffers = Engine::get_framebuffers(swapchainimages.as_slice(), &render_pass);

        let layout = graphics_pipeline.layout();

        let set = PersistentDescriptorSet::new(
            &descriptor_set_allocator,
            layout.set_layouts().get(0).unwrap().clone(),
            [WriteDescriptorSet::image_view_sampler(
                0,
                image_view.clone(),
                sampler,
            )],
        )
        .unwrap();

        let previous_frame_end = Some(
            uploads
                .build()
                .unwrap()
                .execute(queue.clone())
                .unwrap()
                .boxed(),
        );

        // Has its own renderpass. Modify GuiConfig to determine image clear behavior etc.
        // Or with subpass. This means that you must create the renderpass yourself. Egui subpass will then draw on your
        // image.
        //         let mut gui = Gui::new_with_subpass(&event_loop, surface(), queue(), subpass, GuiConfig::default());

        let context = VulkanoContext::new(VulkanoConfig::default());
        let mut windows = VulkanoWindows::default();
        let descriptor = WindowDescriptor {
            width: 420.0,
            height: 420.0,
            ..WindowDescriptor::default()
        };
        windows.create_window(&event_loop, &context, &descriptor, |ci| {
            ci.image_format = Some(vulkano::format::Format::B8G8R8A8_SRGB);
            ci.min_image_count = ci.min_image_count.max(2);
        });
        let renderer = windows.get_primary_renderer_mut().unwrap();
        let egui = Gui::new(
            &event_loop,
            renderer.surface(),
            renderer.graphics_queue(),
            GuiConfig::default(),
        );

        Engine {
            device,
            memory_allocator,
            queue,
            descriptor_set_allocator,
            command_buffer_allocator,
            surface,
            event_loop: Some(event_loop),
            swapchain,
            swapchain_images: swapchainimages,
            framebuffers,
            graphics_pipeline,
            vertex_buffer,
            render_pass,
            viewport,
            set,
            previous_frame_end,
            image,
            image_view,
            recreate_swapchain: false,
            dimensions,
            egui,
            egui_windows: windows,
            main_window_id,
        }
    }

    pub fn get_framebuffers(
        images: &[Arc<SwapchainImage>],
        render_pass: &Arc<RenderPass>,
    ) -> Vec<Arc<Framebuffer>> {
        images
            .iter()
            .map(|image| {
                let view = ImageView::new_default(image.clone()).unwrap();
                Framebuffer::new(
                    render_pass.clone(),
                    FramebufferCreateInfo {
                        attachments: vec![view],
                        ..Default::default()
                    },
                )
                .unwrap()
            })
            .collect::<Vec<_>>()
    }

    pub fn create_buffer_from_iter<T, I>(
        &self,
        iter: I,
        buffer_usage: BufferUsage,
        memory_usage: MemoryUsage,
    ) -> Subbuffer<[T]>
    where
        T: BufferContents,
        I: IntoIterator<Item = T>,
        I::IntoIter: ExactSizeIterator,
    {
        Buffer::from_iter(
            &self.memory_allocator,
            BufferCreateInfo {
                usage: buffer_usage,
                ..Default::default()
            },
            AllocationCreateInfo {
                usage: memory_usage,
                ..Default::default()
            },
            iter,
        )
        .expect("failed to create buffer")
    }

    pub fn create_buffer_from_data<T>(
        &self,
        data: T,
        buffer_usage: BufferUsage,
        memory_usage: MemoryUsage,
    ) -> Subbuffer<T>
    where
        T: BufferContents,
    {
        Buffer::from_data(
            &self.memory_allocator,
            BufferCreateInfo {
                usage: buffer_usage,
                ..Default::default()
            },
            AllocationCreateInfo {
                usage: memory_usage,
                ..Default::default()
            },
            data,
        )
        .unwrap()
    }

    pub fn create_pipeline(&self, shader: Arc<ShaderModule>) -> Arc<ComputePipeline> {
        let compute_pipeline = ComputePipeline::new(
            self.device.clone(),
            shader.entry_point("main").unwrap(),
            &(),
            None,
            |_| {},
        )
        .expect("failed to create compute pipeline");

        compute_pipeline
    }

    pub fn create_descriptor_set(
        &self,
        compute_pipeline: Arc<ComputePipeline>,
        buffers: impl IntoIterator<Item = WriteDescriptorSet>,
    ) -> Arc<PersistentDescriptorSet<StandardDescriptorSetAlloc>> {
        let pipeline_layout = compute_pipeline.layout();
        let descriptor_set_layouts = pipeline_layout.set_layouts();

        let descriptor_set_layout_index = 0;
        let descriptor_set_layout = descriptor_set_layouts
            .get(descriptor_set_layout_index)
            .unwrap();
        PersistentDescriptorSet::new(
            &self.descriptor_set_allocator,
            descriptor_set_layout.clone(),
            buffers,
        )
        .unwrap()
    }

    fn create_command_buffer_builder(
        &self,
        usage: CommandBufferUsage,
    ) -> AutoCommandBufferBuilder<PrimaryAutoCommandBuffer> {
        AutoCommandBufferBuilder::primary(
            &self.command_buffer_allocator,
            self.queue.queue_family_index(),
            usage,
        )
        .unwrap()
    }

    pub fn dispatch(
        &self,
        command_buffer: Arc<PrimaryAutoCommandBuffer>,
    ) -> FenceSignalFuture<CommandBufferExecFuture<NowFuture>> {
        sync::now(self.device.clone())
            .then_execute(self.queue.clone(), command_buffer)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap()
    }

    pub fn create_command_buffer<Pc>(
        &self,
        descriptor_set: Arc<PersistentDescriptorSet>,
        compute_pipeline: Arc<ComputePipeline>,
        worker_counts: [u32; 3],
        push_constants: Pc,
        usage: CommandBufferUsage,
    ) -> PrimaryAutoCommandBuffer
    where
        Pc: BufferContents,
    {
        let mut command_buffer = self.create_command_buffer_builder(usage);
        command_buffer
            .bind_pipeline_compute(compute_pipeline.clone())
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                compute_pipeline.layout().clone(),
                0_u32,
                descriptor_set,
            )
            .push_constants(compute_pipeline.layout().clone(), 0, push_constants)
            .dispatch(worker_counts)
            .unwrap();

        command_buffer.build().unwrap()
    }

    pub fn get_render_pass(&self) -> Arc<RenderPass> {
        vulkano::single_pass_renderpass!(
            self.device.clone(),
            attachments: {
                color: {
                    load: Clear,
                    store: Store,
                    format: self.swapchain.image_format(), // set the format the same as the swapchain
                    samples: 1,
                },
            },
            pass: {
                color: [color],
                depth_stencil: {},
            },
        )
        .unwrap()
    }

    pub fn get_graphics_pipeline(
        vs: Arc<ShaderModule>,
        fs: Arc<ShaderModule>,
        render_pass: Arc<RenderPass>,
        viewport: Viewport,
        device: Arc<Device>,
    ) -> Arc<GraphicsPipeline> {
        GraphicsPipeline::start()
            .vertex_input_state(
                MyVertex::per_vertex()
                    .definition(vs.entry_point("main").unwrap().input_interface())
                    .unwrap(),
            )
            .vertex_shader(vs.entry_point("main").unwrap(), ())
            .input_assembly_state(
                InputAssemblyState::new().topology(PrimitiveTopology::TriangleStrip),
            )
            .viewport_state(ViewportState::viewport_fixed_scissor_irrelevant([viewport]))
            .fragment_shader(fs.entry_point("main").unwrap(), ())
            .render_pass(Subpass::from(render_pass, 0).unwrap())
            .build(device)
            .unwrap()
    }

    pub fn get_command_buffers(
        &self,
        pipeline: &Arc<GraphicsPipeline>,
        framebuffers: &[Arc<Framebuffer>],
        vertex_buffer: &Subbuffer<[MyVertex]>,
        set: Arc<PersistentDescriptorSet>,
    ) -> Vec<Arc<PrimaryAutoCommandBuffer>> {
        framebuffers
            .iter()
            .map(|framebuffer| {
                let mut builder = AutoCommandBufferBuilder::primary(
                    &self.command_buffer_allocator,
                    self.queue.queue_family_index(),
                    CommandBufferUsage::MultipleSubmit,
                )
                .unwrap();

                builder
                    .begin_render_pass(
                        RenderPassBeginInfo {
                            clear_values: vec![Some([0.0, 0.0, 1.0, 1.0].into())],
                            ..RenderPassBeginInfo::framebuffer(framebuffer.clone())
                        },
                        SubpassContents::Inline,
                    )
                    .unwrap()
                    .bind_pipeline_graphics(pipeline.clone())
                    .bind_vertex_buffers(0, vertex_buffer.clone())
                    .bind_descriptor_sets(
                        PipelineBindPoint::Graphics,
                        pipeline.layout().clone(),
                        0,
                        set.clone(),
                    )
                    .draw(vertex_buffer.len() as u32, 1, 0, 0)
                    .unwrap()
                    .end_render_pass()
                    .unwrap();

                Arc::new(builder.build().unwrap())
            })
            .collect()
    }

    fn sized_text(ui: &mut egui::Ui, text: impl Into<String>, size: f32) {
        ui.label(egui::RichText::new(text).size(size));
    }

    pub fn handle_refresh(&mut self, event: Event<()>, cf: &mut ControlFlow) {
        let renderer = self.egui_windows.get_primary_renderer_mut().unwrap();
        match event {
            Event::WindowEvent { event, window_id } if window_id == renderer.window().id() => {
                // Update Egui integration so the UI works!
                let _pass_events_to_game = !self.egui.update(&event);
                match event {
                    WindowEvent::Resized(_) => {
                        renderer.resize();
                    }
                    WindowEvent::ScaleFactorChanged { .. } => {
                        renderer.resize();
                    }
                    WindowEvent::CloseRequested => {
                        *cf = ControlFlow::Exit;
                    }
                    _ => {
                        self.egui.update(&event);
                    }
                }
            }
            Event::MainEventsCleared => {
                renderer.window().request_redraw();
            }
            Event::RedrawEventsCleared => {
                self.egui.begin_frame();

                // println!("handle_refresh start {:?}", event);
                if self.dimensions.width == 0 || self.dimensions.height == 0 {
                    println!("dimensions.width == 0 || dimensions.height == 0");
                    return;
                }

                self.previous_frame_end.as_mut().unwrap().cleanup_finished();

                if self.recreate_swapchain {
                    let (new_swapchain, new_images) =
                        match self.swapchain.recreate(SwapchainCreateInfo {
                            image_extent: self.dimensions.into(),
                            ..self.swapchain.create_info()
                        }) {
                            Ok(r) => {
                                // println!("recreate_swapchain Ok");
                                r
                            }
                            Err(SwapchainCreationError::ImageExtentNotSupported { .. }) => {
                                println!("recreate_swapchain ImageExtentNotSupported");
                                return;
                            }
                            Err(_e) => panic!("failed to recreate swapchain: {_e}"),
                        };

                    self.swapchain = new_swapchain;
                    self.framebuffers = Engine::get_framebuffers(&new_images, &self.render_pass);
                    // window_size_dependent_setup(&new_images, render_pass.clone(), &mut viewport);
                    self.recreate_swapchain = false;
                }

                let (image_index, suboptimal, acquire_future) =
                    match acquire_next_image(self.swapchain.clone(), None) {
                        Ok(r) => {
                            // println!("acquire_next_image Ok");
                            r
                        }
                        Err(AcquireError::OutOfDate) => {
                            // println!("acquire_next_image AcquireError::OutOfDate");
                            self.recreate_swapchain = true;
                            return;
                        }
                        Err(_e) => panic!("failed to acquire next image: {_e}"),
                    };

                if suboptimal {
                    self.recreate_swapchain = true;
                }

                let mut builder = AutoCommandBufferBuilder::primary(
                    &self.command_buffer_allocator,
                    self.queue.queue_family_index(),
                    CommandBufferUsage::OneTimeSubmit,
                )
                .unwrap();
                builder
                    .begin_render_pass(
                        RenderPassBeginInfo {
                            clear_values: vec![Some([0.0, 0.0, 1.0, 1.0].into())],
                            ..RenderPassBeginInfo::framebuffer(
                                self.framebuffers[image_index as usize].clone(),
                            )
                        },
                        SubpassContents::Inline,
                    )
                    .unwrap()
                    .set_viewport(0, [self.viewport.clone()].into_iter())
                    .bind_pipeline_graphics(self.graphics_pipeline.clone())
                    .bind_descriptor_sets(
                        PipelineBindPoint::Graphics,
                        self.graphics_pipeline.layout().clone(),
                        0,
                        self.set.clone(),
                    )
                    .bind_vertex_buffers(0, self.vertex_buffer.clone())
                    .draw(self.vertex_buffer.len() as u32, 1, 0, 0)
                    .unwrap()
                    .end_render_pass()
                    .unwrap();
                let command_buffer = builder.build().unwrap();

                // println!("Future Start");
                let future = self
                    .previous_frame_end
                    .take()
                    .unwrap()
                    .join(acquire_future)
                    .then_execute(self.queue.clone(), command_buffer)
                    .unwrap()
                    .then_swapchain_present(
                        self.queue.clone(),
                        SwapchainPresentInfo::swapchain_image_index(
                            self.swapchain.clone(),
                            image_index,
                        ),
                    )
                    .then_signal_fence_and_flush();

                match future {
                    Ok(future) => {
                        self.previous_frame_end = Some(future.boxed());
                    }
                    Err(FlushError::OutOfDate) => {
                        println!("Future FlushError::OutOfDate");
                        self.recreate_swapchain = true;
                        self.previous_frame_end = Some(sync::now(self.device.clone()).boxed());
                    }
                    Err(_e) => {
                        println!("failed to flush future: {_e}");
                        self.previous_frame_end = Some(sync::now(self.device.clone()).boxed());
                    }
                }

                // Render UI
                // Acquire swapchain future
                let before_future = renderer.acquire().unwrap();
                // Render gui
                let after_future = self
                    .egui
                    .draw_on_image(before_future, renderer.swapchain_image_view());
                // Present swapchain
                renderer.present(after_future, true);
            }
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                println!("WindowEvent::CloseRequested {:?}", event);
                *cf = ControlFlow::Exit;
            }
            Event::WindowEvent {
                event: WindowEvent::Resized(_),
                ..
            } => {
                println!("WindowEvent::Resized {:?}", event);
                self.recreate_swapchain = true;
                self.dimensions = self
                    .surface
                    .object()
                    .unwrap()
                    .downcast_ref::<Window>()
                    .unwrap()
                    .inner_size();
            }
            _ => {}
        }
    }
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
