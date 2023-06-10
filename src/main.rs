use std::io::Cursor;
use std::sync::Arc;

use vulkano::buffer::{Buffer, BufferContents, BufferCreateInfo, BufferUsage, Subbuffer};
use vulkano::command_buffer::allocator::{
    StandardCommandBufferAllocator, StandardCommandBufferAllocatorCreateInfo,
};
use vulkano::command_buffer::{AutoCommandBufferBuilder, CommandBufferExecFuture, CommandBufferUsage, PrimaryAutoCommandBuffer, PrimaryCommandBufferAbstract};
use vulkano::descriptor_set::allocator::{
    StandardDescriptorSetAlloc, StandardDescriptorSetAllocator,
};
use vulkano::descriptor_set::{DescriptorSetsCollection, PersistentDescriptorSet, WriteDescriptorSet};
use vulkano::device::physical::PhysicalDeviceType;
use vulkano::device::{Device, Queue};
use vulkano::image::view::ImageView;
use vulkano::image::{ImageUsage, ImmutableImage, MipmapsCount, StorageImage};
use vulkano::image::SwapchainImage;
use vulkano::memory::allocator::{MemoryUsage, StandardMemoryAllocator};
use vulkano::pipeline::graphics::input_assembly::{InputAssemblyState, PrimitiveTopology};
use vulkano::pipeline::graphics::vertex_input::{
    VertexBufferDescription, VertexDefinition,
    VertexInputState,
};
use vulkano::pipeline::graphics::viewport::{Viewport, ViewportState};
use vulkano::pipeline::{GraphicsPipeline, PipelineLayout};
use vulkano::pipeline::{ComputePipeline, Pipeline, PipelineBindPoint};
use vulkano::render_pass::RenderPass;
use vulkano::render_pass::Subpass;
use vulkano::render_pass::{Framebuffer, FramebufferCreateInfo};
use vulkano::shader::ShaderModule;
use vulkano::swapchain::{acquire_next_image, AcquireError, Surface, Swapchain, SwapchainCreateInfo, SwapchainCreationError, SwapchainPresentInfo};
use vulkano::sync;
use vulkano::sync::future::{FenceSignalFuture, NowFuture};
use vulkano::sync::{FlushError, GpuFuture};
use winit::event_loop::EventLoop;
use winit::window::Window;
use vulkano::command_buffer::{RenderPassBeginInfo, SubpassContents};
use vulkano::pipeline::graphics::color_blend::ColorBlendState;
use vulkano::pipeline::graphics::multisample::MultisampleState;
use vulkano::pipeline::graphics::rasterization::RasterizationState;
use vulkano::pipeline::graphics::vertex_input::Vertex;
use vulkano::pipeline::layout::PipelineLayoutCreateInfo;
use vulkano::sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo};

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
    _PixelOffset: [f32; 2],
    // 4 * 2  40
    screenSize: [i32; 2],
    // 4 * 2  48
    iterations: i32,
    // 4      52
    _Seed: f32,
    // 4      56
    objectcount: i32,
    // 4      60
    _sample: i32,
    // 4      64
    _samples: i32,
    // 4      68
    dt: f32,
    // 4      72
    mouse_movement: [f32; 2], // 4 * 2  80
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

struct Engine {
    device: Arc<Device>,
    memory_allocator: StandardMemoryAllocator,
    queue: Arc<Queue>,
    descriptor_set_allocator: StandardDescriptorSetAllocator,
    command_buffer_allocator: StandardCommandBufferAllocator,
    surface: Arc<Surface>,
    event_loop: Option<EventLoop<()>>,
    swapchain: Arc<Swapchain>,
    swapchainimages: Vec<Arc<SwapchainImage>>,
}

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

                // Note that there exists `PhysicalDeviceType::Other`, however,
                // `PhysicalDeviceType` is a non-exhaustive enum. Thus, one should
                // match wildcard `_` to catch all unknown device types.
                _ => 4,
            })
            .expect("no device available");

        let mut i = 0;
        for dev in instance
            .enumerate_physical_devices()
            .expect("could not enumerate devices")
        {
            println!("{} - {}", i, dev.properties().device_name);
            i += 1;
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

        Engine {
            device,
            memory_allocator,
            queue,
            descriptor_set_allocator,
            command_buffer_allocator,
            surface,
            event_loop: Some(event_loop),
            swapchain,
            swapchainimages,
        }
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
        use vulkano::memory::allocator::{AllocationCreateInfo, MemoryUsage};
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
        use vulkano::memory::allocator::AllocationCreateInfo;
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

        return compute_pipeline;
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

    fn create_command_buffer_builder(&self) -> AutoCommandBufferBuilder<PrimaryAutoCommandBuffer> {
        AutoCommandBufferBuilder::primary(
            &self.command_buffer_allocator,
            self.queue.queue_family_index(),
            CommandBufferUsage::MultipleSubmit,
        )
        .unwrap()
    }

    pub fn dispatch<Pc>(
        &mut self,
        descriptor_set: Arc<PersistentDescriptorSet>,
        compute_pipeline: Arc<ComputePipeline>,
        worker_count_1d: u32,
        push_constants: Pc,
    ) -> FenceSignalFuture<CommandBufferExecFuture<NowFuture>>
    where
        Pc: BufferContents,
    {
        let work_group_counts = [worker_count_1d, worker_count_1d, 1];

        let mut command_buffer = self.create_command_buffer_builder();
        command_buffer
            .bind_pipeline_compute(compute_pipeline.clone())
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                compute_pipeline.layout().clone(),
                0 as u32,
                descriptor_set,
            )
            .push_constants(compute_pipeline.layout().clone(), 0, push_constants)
            .dispatch(work_group_counts)
            .unwrap();

        let command_buffer = command_buffer.build().unwrap();

        sync::now(self.device.clone())
            .then_execute(self.queue.clone(), command_buffer)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap()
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
        &self,
        vs: Arc<ShaderModule>,
        fs: Arc<ShaderModule>,
        render_pass: Arc<RenderPass>,
        viewport: Viewport,
    ) -> Arc<GraphicsPipeline> {
        GraphicsPipeline::start()
            .vertex_input_state(MyVertex::per_vertex()
                                    .definition(&vs.entry_point("main").unwrap().input_interface())
                                    .unwrap()
            )
            .vertex_shader(vs.entry_point("main").unwrap(), ())
            .input_assembly_state(
                InputAssemblyState::new().topology(PrimitiveTopology::TriangleStrip)
            )
            .viewport_state(ViewportState::viewport_fixed_scissor_irrelevant([viewport]))
            .fragment_shader(fs.entry_point("main").unwrap(), ())
            .render_pass(Subpass::from(render_pass, 0).unwrap())
            .build(self.device.clone())
            .unwrap()
    }

    pub fn get_command_buffers(
        &self,
        pipeline: &Arc<GraphicsPipeline>,
        framebuffers: &[Arc<Framebuffer>],
        vertex_buffer: &Subbuffer<[MyVertex]>,
        set: Arc<PersistentDescriptorSet>
    ) -> Vec<Arc<PrimaryAutoCommandBuffer>>
    {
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

    pub fn run_event_loop(
        mut self,
        mut framebuffers: Vec<Arc<Framebuffer>>,
        graphics_pipeline: Arc<GraphicsPipeline>,
        vertex_buffer: Subbuffer<[MyVertex]>,
        render_pass: Arc<RenderPass>,
        mut viewport: Viewport,
        vs: Arc<ShaderModule>,
        fs: Arc<ShaderModule>,
        texture: Arc<ImageView<StorageImage>>,
        sampler: Arc<Sampler>,
        uploads: AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>
    ) {
        use winit::event::{Event, WindowEvent};
        use winit::event_loop::ControlFlow;

        let mut window_resized = false;
        let mut recreate_swapchain = false;


        let layout = graphics_pipeline.layout();

        let set = PersistentDescriptorSet::new(
            &self.descriptor_set_allocator,
            layout.set_layouts().get(0).unwrap().clone(),
            [WriteDescriptorSet::image_view_sampler(0, texture, sampler)],
        )
            .unwrap();


        let mut command_buffers =
            self.get_command_buffers(&graphics_pipeline, &framebuffers, &vertex_buffer, set.clone());


        let mut previous_frame_end = Some(
            uploads
                .build()
                .unwrap()
                .execute(self.queue.clone())
                .unwrap()
                .boxed(),
        );


        self.event_loop.take().unwrap().run(move |event, _, cf| {
            match event {
                Event::WindowEvent {
                    event: WindowEvent::CloseRequested,
                    ..
                } => {
                    *cf = ControlFlow::Exit;
                }
                Event::WindowEvent {
                    event: WindowEvent::Resized(_),
                    ..
                } => {
                    window_resized = true;
                }
                Event::RedrawEventsCleared => {
                    let dimensions = self
                        .surface
                        .object()
                        .unwrap()
                        .downcast_ref::<Window>()
                        .unwrap()
                        .inner_size();

                    if dimensions.width == 0 || dimensions.height == 0 {
                        return;
                    }

                    previous_frame_end.as_mut().unwrap().cleanup_finished();

                    if recreate_swapchain {
                        let (new_swapchain, new_images) = match self.swapchain.recreate(SwapchainCreateInfo {
                            image_extent: dimensions.into(),
                            ..self.swapchain.create_info()
                        }) {
                            Ok(r) => r,
                            Err(SwapchainCreationError::ImageExtentNotSupported { .. }) => return,
                            Err(e) => panic!("failed to recreate swapchain: {e}"),
                        };

                        self.swapchain = new_swapchain;
                        framebuffers = get_framebuffers(&new_images, &render_pass);
                            // window_size_dependent_setup(&new_images, render_pass.clone(), &mut viewport);
                        recreate_swapchain = false;
                    }

                    let (image_index, suboptimal, acquire_future) =
                        match acquire_next_image(self.swapchain.clone(), None) {
                            Ok(r) => r,
                            Err(AcquireError::OutOfDate) => {
                                recreate_swapchain = true;
                                return;
                            }
                            Err(e) => panic!("failed to acquire next image: {e}"),
                        };

                    if suboptimal {
                        recreate_swapchain = true;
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
                                    framebuffers[image_index as usize].clone(),
                                )
                            },
                            SubpassContents::Inline,
                        )
                        .unwrap()
                        .set_viewport(0, [viewport.clone()].into_iter())
                        .bind_pipeline_graphics(graphics_pipeline.clone())
                        .bind_descriptor_sets(
                            PipelineBindPoint::Graphics,
                            graphics_pipeline.layout().clone(),
                            0,
                            set.clone(),
                        )
                        .bind_vertex_buffers(0, vertex_buffer.clone())
                        .draw(vertex_buffer.len() as u32, 1, 0, 0)
                        .unwrap()
                        .end_render_pass()
                        .unwrap();
                    let command_buffer = builder.build().unwrap();

                    let future = previous_frame_end
                        .take()
                        .unwrap()
                        .join(acquire_future)
                        .then_execute(self.queue.clone(), command_buffer)
                        .unwrap()
                        .then_swapchain_present(
                            self.queue.clone(),
                            SwapchainPresentInfo::swapchain_image_index(self.swapchain.clone(), image_index),
                        )
                        .then_signal_fence_and_flush();

                    match future {
                        Ok(future) => {
                            previous_frame_end = Some(future.boxed());
                        }
                        Err(FlushError::OutOfDate) => {
                            recreate_swapchain = true;
                            previous_frame_end = Some(sync::now(self.device.clone()).boxed());
                        }
                        Err(e) => {
                            println!("failed to flush future: {e}");
                            previous_frame_end = Some(sync::now(self.device.clone()).boxed());
                        }
                    }

                    /*
                    if window_resized || recreate_swapchain {
                        recreate_swapchain = false;

                        let new_dimensions = self
                            .surface
                            .object()
                            .unwrap()
                            .downcast_ref::<Window>()
                            .unwrap()
                            .inner_size();

                        let (new_swapchain, new_images) =
                            match self.swapchain.recreate(SwapchainCreateInfo {
                                image_extent: new_dimensions.into(),
                                ..self.swapchain.create_info()
                            }) {
                                Ok(r) => r,
                                Err(SwapchainCreationError::ImageExtentNotSupported { .. }) => {
                                    return
                                }
                                Err(e) => panic!("failed to recreate swapchain: {e}"),
                            };
                        self.swapchain = new_swapchain;
                        let new_framebuffers = get_framebuffers(&new_images, &render_pass);

                        if window_resized {
                            window_resized = false;

                            viewport.dimensions = new_dimensions.into();
                            let new_pipeline = self.get_graphics_pipeline(
                                vs.clone(),
                                fs.clone(),
                                render_pass.clone(),
                                viewport.clone(),
                            );

                            command_buffers = self.get_command_buffers(
                                &new_pipeline,
                                &new_framebuffers,
                                &vertex_buffer,
                                set.clone()
                            );
                        }
                    }

                    let (image_i, suboptimal, acquire_future) =
                        match vulkano::swapchain::acquire_next_image(self.swapchain.clone(), None) {
                            Ok(r) => r,
                            Err(AcquireError::OutOfDate) => {
                                recreate_swapchain = true;
                                return;
                            }
                            Err(e) => panic!("failed to acquire next image: {e}"),
                        };

                    if suboptimal {
                        recreate_swapchain = true;
                    }

                    // wait for the fence related to this image to finish (normally this would be the oldest fence)
                    if let Some(image_fence) = &fences[image_i as usize] {
                        image_fence.wait(None).unwrap();
                    }

                    let previous_future = match fences[previous_fence_i as usize].clone() {
                        // Create a NowFuture
                        None => {
                            let mut now = sync::now(self.device.clone());
                            now.cleanup_finished();

                            now.boxed()
                        }
                        // Use the existing FenceSignalFuture
                        Some(fence) => fence.boxed(),
                    };

                    let future = previous_future
                        .join(acquire_future)
                        .then_execute(
                            self.queue.clone(),
                            command_buffers[image_i as usize].clone(),
                        )
                        .unwrap()
                        .then_swapchain_present(
                            self.queue.clone(),
                            SwapchainPresentInfo::swapchain_image_index(
                                self.swapchain.clone(),
                                image_i,
                            ),
                        )
                        .then_signal_fence_and_flush();

                    fences[image_i as usize] = match future {
                        Ok(value) => Some(Arc::new(value)),
                        Err(FlushError::OutOfDate) => {
                            recreate_swapchain = true;
                            None
                        }
                        Err(e) => {
                            println!("failed to flush future: {e}");
                            None
                        }
                    };

                    previous_fence_i = image_i;
                    */
                }
                _ => (),
            }
        });
    }
}

fn main() {
    let mut engine: Engine = Engine::new();

    use vulkano::format::Format;
    use vulkano::image::{ImageDimensions, StorageImage};

    let image = StorageImage::new(
        &engine.memory_allocator,
        ImageDimensions::Dim2d {
            width: 1024,
            height: 1024,
            array_layers: 1, // images can be arrays of layers
        },
        Format::R32G32B32A32_SFLOAT,
        Some(engine.queue.queue_family_index()),
    )
    .unwrap();

    let view = ImageView::new_default(image.clone()).unwrap();

    mod cs {
        vulkano_shaders::shader! {
            ty: "compute",
            path: "shader.compute"
        }
    }

    let compute_pipeline = engine
        .create_pipeline(cs::load(engine.device.clone()).expect("failed to create shader module"));
    let mut push_constants = cs::PushConstants {
        a: 1 as i32,
    };

    let my_struct = ShaderObject {
        camera_position: [0.0, 0.0, 0.0, 0.0],
        camera_rotation: [0.0, 0.0, 0.0, 0.0],
        _PixelOffset: [0.0, 0.0],
        screenSize: [0, 0],
        iterations: 5,
        _Seed: 0.0,
        objectcount: 0,
        _sample: 0,
        _samples: 0,
        dt: 0.0,
        mouse_movement: [0.0, 0.0],
    };

    let struct_buffer = engine.create_buffer_from_iter(
        [my_struct.clone()],
        BufferUsage::STORAGE_BUFFER,
        MemoryUsage::Upload,
    );

    let shader_data_buffer = engine.create_buffer_from_data(
        my_struct.clone(),
        BufferUsage::UNIFORM_BUFFER,
        MemoryUsage::Upload,
    );
    let data_iter = 0..65536u32;
    let data_buffer =
        engine.create_buffer_from_iter(data_iter, BufferUsage::STORAGE_BUFFER, MemoryUsage::Upload);

    // let image_data_buffer = engine.create_buffer_from_iter((0..1024 * 1024 * 4).map(|_| 0u8),
    //                                                        BufferUsage::TRANSFER_DST,
    //                                                        MemoryUsage::Download);

    let descriptor_set = engine.create_descriptor_set(
        compute_pipeline.clone(),
        [
            WriteDescriptorSet::buffer(0, data_buffer.clone()),
            WriteDescriptorSet::buffer(1, struct_buffer.clone()),
            WriteDescriptorSet::buffer(2, shader_data_buffer.clone()),
            WriteDescriptorSet::image_view(4, view.clone()),
        ], // 0 is the binding
    );

    push_constants.a = 5;
    engine
        .dispatch(
            descriptor_set.clone(),
            compute_pipeline.clone(),
            1024,
            push_constants,
        )
        .wait(None)
        .unwrap();
    let mut content = data_buffer.read().unwrap();
    for (n, val) in content.iter().enumerate() {
        // assert_eq!(*val, n as u32 * (push_constants.a + 5 + 5) as u32);
    }
    drop(content);
    push_constants.a = 10;
    engine
        .dispatch(
            descriptor_set.clone(),
            compute_pipeline.clone(),
            64,
            push_constants,
        )
        .wait(None)
        .unwrap();
    let content = data_buffer.read().unwrap();
    for (n, val) in content.iter().enumerate() {
        // assert_eq!(*val, n as u32 * (push_constants.a + 5 + 5) as u32 * 15);
    }

    println!("Everything succeeded!");

    let render_pass = engine.get_render_pass();

    let viewport = Viewport {
        origin: [0.0, 0.0],
        dimensions: engine
            .surface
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
                tex_coords = position + vec2(0.5);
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
    //
    // let vertex1 = MyVertex {
    //     position: [-0.5, -0.5, 0.0, 0.0],
    // };
    // let vertex2 = MyVertex {
    //     position: [0.0, 0.5, 0.0, 0.0],
    // };
    // let vertex3 = MyVertex {
    //     position: [0.5, -0.25, 0.0, 0.0],
    // };

    // let vertex1 = MyVertex {
    //     position: [-1.0, -1.0, 0.0, 0.0],
    // };
    // let vertex2 = MyVertex {
    //     position: [-1.0,  1.0, 0.0, 1.0],
    // };
    // let vertex3 = MyVertex {
    //     position: [1.0, -1.0, 1.0, 0.0],
    // };
    // let vertex4 = MyVertex {
    //     position: [1.0,  1.0, 1.0, 1.0],
    // };

    let vertices = [
        MyVertex {
            position: [-0.5, -0.5],
        },
        MyVertex {
            position: [-0.5, 0.5],
        },
        MyVertex {
            position: [0.5, -0.5],
        },
        MyVertex {
            position: [0.5, 0.5],
        },
    ];

    let vertex_buffer = engine.create_buffer_from_iter(
        vertices,
        BufferUsage::VERTEX_BUFFER,
        MemoryUsage::Upload,
    );

    let vs = vs::load(engine.device.clone()).expect("failed to create shader module");
    let fs = fs::load(engine.device.clone()).expect("failed to create shader module");
























    let mut uploads = engine.create_command_buffer_builder();

    let texture = {
        let png_bytes = include_bytes!("image_img.png").to_vec();
        let cursor = Cursor::new(png_bytes);
        let decoder = png::Decoder::new(cursor);
        let mut reader = decoder.read_info().unwrap();
        let info = reader.info();
        let dimensions = ImageDimensions::Dim2d {
            width: info.width,
            height: info.height,
            array_layers: 1,
        };
        let mut image_data = Vec::new();
        image_data.resize((info.width * info.height * 4) as usize, 0);
        reader.next_frame(&mut image_data).unwrap();

        let image = ImmutableImage::from_iter(
            &engine.memory_allocator,
            image_data,
            dimensions,
            MipmapsCount::One,
            Format::R8G8B8A8_SRGB,
            &mut uploads,
        )
            .unwrap();
        ImageView::new_default(image).unwrap()
    };

    let sampler = Sampler::new(
        engine.device.clone(),
        SamplerCreateInfo {
            mag_filter: Filter::Linear,
            min_filter: Filter::Linear,
            address_mode: [SamplerAddressMode::Repeat; 3],
            ..Default::default()
        },
    )
        .unwrap();











    let pipeline = {
        let vs = vs.entry_point("main")
            .unwrap();
        let fs = fs.entry_point("main")
            .unwrap();
        let vertex_input_state = MyVertex::per_vertex()
            .definition(&vs.input_interface())
            .unwrap();
        // let stages = [
        //     PipelineShaderStageCreateInfo::entry_point(vs),
        //     PipelineShaderStageCreateInfo::entry_point(fs),
        // ];
        GraphicsPipeline::start()
            .vertex_input_state(vertex_input_state)
            .input_assembly_state(InputAssemblyState::new().topology(PrimitiveTopology::TriangleStrip))
            .viewport_state(ViewportState::viewport_dynamic_scissor_irrelevant())
            .rasterization_state(RasterizationState::default())
            .multisample_state(MultisampleState::default())
            .color_blend_state(ColorBlendState::new(Subpass::from(render_pass.clone(), 0).unwrap().num_color_attachments()).blend_alpha())
            .render_pass(Subpass::from(render_pass.clone(), 0).unwrap())



                // stages: stages.into_iter().collect(),
                // vertex_input_state: Some(vertex_input_state),
                // input_assembly_state: Some(
                //     InputAssemblyState::new().topology(PrimitiveTopology::TriangleStrip),
                // ),
                // viewport_state: Some(ViewportState::viewport_dynamic_scissor_irrelevant()),
                // rasterization_state: Some(RasterizationState::default()),
                // multisample_state: Some(MultisampleState::default()),
                // color_blend_state: Some(
                //     ColorBlendState::new(subpass.num_color_attachments()).blend_alpha(),
                // ),
    };


















    let graphics_pipeline = engine.get_graphics_pipeline(
        vs.clone(),
        fs.clone(),
        engine.get_render_pass(),
        viewport.clone(),
    );

    let framebuffers = get_framebuffers(engine.swapchainimages.as_slice(), &render_pass);


    engine.run_event_loop(
        framebuffers,
        graphics_pipeline,
        vertex_buffer,
        render_pass,
        viewport,
        vs,
        fs,
        view,
        sampler,
        uploads
    );
}
