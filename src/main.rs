use std::sync::Arc;

use vulkano::buffer::{Buffer, BufferContents, BufferCreateInfo, BufferUsage, Subbuffer};
use vulkano::command_buffer::allocator::{
    StandardCommandBufferAllocator, StandardCommandBufferAllocatorCreateInfo,
};
use vulkano::command_buffer::{
    AutoCommandBufferBuilder, CommandBufferExecFuture, CommandBufferUsage, PrimaryAutoCommandBuffer,
};
use vulkano::descriptor_set::allocator::{
    StandardDescriptorSetAlloc, StandardDescriptorSetAllocator,
};
use vulkano::descriptor_set::{PersistentDescriptorSet, WriteDescriptorSet};
use vulkano::device::{Device, Queue};
use vulkano::device::physical::PhysicalDeviceType;
use vulkano::memory::allocator::{MemoryUsage, StandardMemoryAllocator};
use vulkano::pipeline::{ComputePipeline, Pipeline, PipelineBindPoint};
use vulkano::shader::ShaderModule;
use vulkano_win::VkSurfaceBuild;
use vulkano::sync;
use vulkano::sync::future::{FenceSignalFuture, NowFuture};
use vulkano::sync::GpuFuture;
use winit::event::Event::WindowEvent;
use winit::event_loop::EventLoop;
use winit::window::Window;
use vulkano::image::ImageUsage;
use vulkano::swapchain::{Swapchain, SwapchainCreateInfo};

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

struct Engine {
    device: Arc<Device>,
    memory_allocator: StandardMemoryAllocator,
    queue: Arc<Queue>,
    descriptor_set_allocator: StandardDescriptorSetAllocator,
    command_buffer_allocator: StandardCommandBufferAllocator,
    // surface: Arc<Surface>,
    event_loop: EventLoop<()>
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

        let mut physical_devices = instance
            .enumerate_physical_devices()
            .expect("could not enumerate devices")
            .peekable();
        // .next()
        // .expect("no devices available");

        // let physical_device_a = physical_devices.peek().expect("");


        use vulkano_win::VkSurfaceBuild;
        use winit::event_loop::{EventLoop};
        use winit::window::{WindowBuilder};

        let event_loop = EventLoop::new();  // ignore this for now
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

        // let physical_device = physical_devices.peek().expect("").clone();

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
        use vulkano::device::{Device, DeviceCreateInfo, QueueCreateInfo};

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

        use vulkano::swapchain::{
            self, AcquireError, Swapchain, SwapchainCreateInfo, SwapchainCreationError,
            SwapchainPresentInfo,
        };

        let caps = device.physical_device()
            .surface_capabilities(&surface, Default::default())
            .expect("failed to get surface capabilities");

        let window = surface.object().unwrap().downcast_ref::<Window>().unwrap();
        let dimensions = window.inner_size();
        let composite_alpha = caps.supported_composite_alpha.into_iter().next().unwrap();
        let image_format = Some(
            device.physical_device()
                .surface_formats(&surface, Default::default())
                .unwrap()[0]
                .0,
        );

        use vulkano::image::ImageUsage;

        let (swapchain, images) = Swapchain::new(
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
            event_loop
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
        use vulkano::pipeline::ComputePipeline;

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
        let work_group_counts = [worker_count_1d, 1, 1];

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

    use vulkano::image::view::ImageView;

    let view = ImageView::new_default(image.clone()).unwrap();

    // image.save("image.png").unwrap();

    mod cs {
        vulkano_shaders::shader! {
            ty: "compute",
            path: "shader.compute"
        }
    }

    let compute_pipeline = engine
        .create_pipeline(cs::load(engine.device.clone()).expect("failed to create shader module"));
    let mut push_constants = cs::PushConstants {
        // end_color: self.end_color,
        // c: c.into(),
        // scale: scale.into(),
        // translation: translation.into(),
        // palette_size: self.palette_size,
        // max_iters: max_iters as i32,
        // is_julia: is_julia as u32,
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
        assert_eq!(*val, n as u32 * (push_constants.a + 5 + 5) as u32);
    }
    drop(content);
    push_constants.a = 10;
    engine
        .dispatch(
            descriptor_set.clone(),
            compute_pipeline.clone(),
            1024,
            push_constants,
        )
        .wait(None)
        .unwrap();
    let content = data_buffer.read().unwrap();
    for (n, val) in content.iter().enumerate() {
        assert_eq!(*val, n as u32 * (push_constants.a + 5 + 5) as u32 * 15);
    }

    println!("Everything succeeded!");

    use winit::event::{Event, WindowEvent};
    use winit::event_loop::ControlFlow;

    engine.event_loop.run(|event, _, control_flow| {
        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                *control_flow = ControlFlow::Exit;
            },
            _ => ()
        }
    });
}
