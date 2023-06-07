use std::fs;
use std::sync::Arc;
use vulkano::device::{Device, Queue};
use vulkano::sync;
use vulkano::sync::GpuFuture;
use vulkano::memory::allocator::StandardMemoryAllocator;
use vulkano::buffer::{Buffer, BufferContents, BufferCreateInfo, BufferUsage, Subbuffer};
use vulkano::pipeline::ComputePipeline;
use vulkano::shader::ShaderModule;

struct Engine{
    device: Arc<Device>,
    memory_allocator: StandardMemoryAllocator,
    queue: Arc<Queue>
}

impl Engine {
    fn new() -> Engine {
        use vulkano::VulkanLibrary;
        use vulkano::instance::{Instance, InstanceCreateInfo};

        let library = VulkanLibrary::new().expect("no local Vulkan library/DLL");
        let instance = Instance::new(
            library,
            InstanceCreateInfo {
                enumerate_portability: true,
                ..Default::default()
            },
        )
            .expect("failed to create instance");

        let physical_device = instance
            .enumerate_physical_devices()
            .expect("could not enumerate devices")
            .next()
            .expect("no devices available");

        for family in physical_device.queue_family_properties() {
            println!("Found a queue family with {:?} queue(s)", family.queue_count);
        }

        use vulkano::device::QueueFlags;

        let queue_family_index = physical_device
            .queue_family_properties()
            .iter()
            .enumerate()
            .position(|(_queue_family_index, queue_family_properties)| {
                queue_family_properties.queue_flags.contains(QueueFlags::GRAPHICS)
            })
            .expect("couldn't find a graphical queue family") as u32;

        use vulkano::device::{Device, DeviceCreateInfo, QueueCreateInfo};

        let (device, mut queues) = Device::new(
            physical_device,
            DeviceCreateInfo {
                // here we pass the desired queue family to use by index
                queue_create_infos: vec![QueueCreateInfo {
                    queue_family_index,
                    ..Default::default()
                }],
                ..Default::default()
            },
        )
            .expect("failed to create device");

        let queue = queues.next().unwrap();

        let memory_allocator = StandardMemoryAllocator::new_default(device.clone());

        Engine{
            device,
            memory_allocator,
            queue
        }
    }

    pub fn create_buffer_from_iter<T, I>(&self, iter: I) -> Subbuffer<[T]>
        where
            T: BufferContents,
            I: IntoIterator<Item = T>,
            I::IntoIter: ExactSizeIterator,
    {
        use vulkano::memory::allocator::{AllocationCreateInfo, MemoryUsage};
        Buffer::from_iter(
            &self.memory_allocator,
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                usage: MemoryUsage::Upload,
                ..Default::default()
            },
            iter,
        )
            .expect("failed to create buffer")
    }

    pub fn create_pipeline(&self, shader: Arc<ShaderModule>) -> Arc<ComputePipeline> {
        use vulkano::pipeline::ComputePipeline;

        ComputePipeline::new(
            self.device.clone(),
            shader.entry_point("main").unwrap(),
            &(),
            None,
            |_| {},
        ).expect("failed to create compute pipeline")
    }
}

fn main() {
    let engine: Engine = Engine::new();


    let data_iter = 0..65536u32;
    let data_buffer = engine.create_buffer_from_iter(data_iter);

    mod cs {
        vulkano_shaders::shader! {
            path: "shader.compute",
            ty: "compute"
        }
    }
    let shader = cs::load(engine.device.clone())
        .expect("failed to create shader module");

    let compute_pipeline = engine.create_pipeline(shader);

    use vulkano::pipeline::Pipeline;
    use vulkano::descriptor_set::{PersistentDescriptorSet, WriteDescriptorSet};
    use vulkano::descriptor_set::allocator::StandardDescriptorSetAllocator;

    let descriptor_set_allocator = StandardDescriptorSetAllocator::new(engine.device.clone());
    let pipeline_layout = compute_pipeline.layout();
    let descriptor_set_layouts = pipeline_layout.set_layouts();

    let descriptor_set_layout_index = 0;
    let descriptor_set_layout = descriptor_set_layouts
        .get(descriptor_set_layout_index)
        .unwrap();
    let descriptor_set = PersistentDescriptorSet::new(
        &descriptor_set_allocator,
        descriptor_set_layout.clone(),
        [WriteDescriptorSet::buffer(0, data_buffer.clone())], // 0 is the binding
    )
        .unwrap();

    use vulkano::command_buffer::allocator::{
        StandardCommandBufferAllocator, StandardCommandBufferAllocatorCreateInfo,
    };
    use vulkano::command_buffer::{AutoCommandBufferBuilder, CommandBufferUsage};
    use vulkano::pipeline::PipelineBindPoint;

    let command_buffer_allocator = StandardCommandBufferAllocator::new(
        engine.device.clone(),
        StandardCommandBufferAllocatorCreateInfo::default(),
    );

    let mut command_buffer_builder = AutoCommandBufferBuilder::primary(
        &command_buffer_allocator,
        engine.queue.queue_family_index(),
        CommandBufferUsage::OneTimeSubmit,
    )
        .unwrap();

    let work_group_counts = [1024, 1, 1];

    command_buffer_builder
        .bind_pipeline_compute(compute_pipeline.clone())
        .bind_descriptor_sets(
            PipelineBindPoint::Compute,
            compute_pipeline.layout().clone(),
            descriptor_set_layout_index as u32,
            descriptor_set,
        )
        .dispatch(work_group_counts)
        .unwrap();

    let command_buffer = command_buffer_builder.build().unwrap();

    let future = sync::now(engine.device.clone())
        .then_execute(engine.queue.clone(), command_buffer)
        .unwrap()
        .then_signal_fence_and_flush()
        .unwrap();

    future.wait(None).unwrap();

    let content = data_buffer.read().unwrap();
    for (n, val) in content.iter().enumerate() {
        assert_eq!(*val, n as u32 * 12);
    }

    println!("Everything succeeded!");
}
