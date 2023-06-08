use std::any::Any;
use std::{fmt, fs};
use std::sync::Arc;
use vulkano::device::{Device, Queue, QueueFlags};
use vulkano::sync;
use vulkano::sync::GpuFuture;
use vulkano::memory::allocator::{MemoryUsage, StandardMemoryAllocator};
use vulkano::buffer::{Buffer, BufferContents, BufferCreateInfo, BufferUsage, Subbuffer};
use vulkano::command_buffer::allocator::{StandardCommandBufferAllocator, StandardCommandBufferAllocatorCreateInfo};
use vulkano::command_buffer::{AutoCommandBufferBuilder, CommandBufferExecFuture, CommandBufferUsage, PrimaryAutoCommandBuffer};
use vulkano::descriptor_set::allocator::{StandardDescriptorSetAlloc, StandardDescriptorSetAllocator};
use vulkano::descriptor_set::{DescriptorSet, PersistentDescriptorSet, WriteDescriptorSet};
use vulkano::pipeline::{ComputePipeline, Pipeline, PipelineBindPoint};
use vulkano::shader::ShaderModule;
use vulkano::shader::spirv::ImageChannelOrder::A;
use vulkano::sync::future::{FenceSignalFuture, NowFuture};

#[derive(BufferContents)]
#[repr(C)]
struct ShaderObject {
    a: u32,
    b: u32,
}

struct Engine{
    device: Arc<Device>,
    memory_allocator: StandardMemoryAllocator,
    queue: Arc<Queue>,
    descriptor_set_allocator: StandardDescriptorSetAllocator,
    command_buffer_allocator: StandardCommandBufferAllocator,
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

        let mut physical_devices = instance
            .enumerate_physical_devices()
            .expect("could not enumerate devices").peekable();
            // .next()
            // .expect("no devices available");

        // let physical_device_a = physical_devices.peek().expect("");

        let physical_device = physical_devices.peek().expect("").clone();

        let mut i = 0;
        for dev in physical_devices{
            println!("{} - {}", i, dev.properties().device_name);
            i += 1;
        }

        for family in physical_device.queue_family_properties() {
            println!("Found a queue family with {:?} queue(s)", family.queue_count);
            let mut supported_flags: String = "".to_owned();
            let all_flags = [QueueFlags::GRAPHICS, QueueFlags::COMPUTE, QueueFlags::TRANSFER, QueueFlags::SPARSE_BINDING,
                QueueFlags::PROTECTED, QueueFlags::VIDEO_DECODE, QueueFlags::VIDEO_ENCODE, QueueFlags::OPTICAL_FLOW];
            let all_flags_names = ["GRAPHICS", "COMPUTE", "TRANSFER", "SPARSE_BINDING",
                "PROTECTED", "VIDEO_DECODE", "VIDEO_ENCODE", "OPTICAL_FLOW"];
            for i in 0..all_flags.len(){
                if family.queue_flags.contains(all_flags[i]) {
                    supported_flags.push_str(all_flags_names[i]);
                    supported_flags.push(' ');
                }
            }
            println!("{}", supported_flags);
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


        let descriptor_set_allocator = StandardDescriptorSetAllocator::new(device.clone());
        let command_buffer_allocator = StandardCommandBufferAllocator::new(
            device.clone(),
            StandardCommandBufferAllocatorCreateInfo::default(),
        );

        Engine{
            device,
            memory_allocator,
            queue,
            descriptor_set_allocator,
            command_buffer_allocator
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


    pub fn create_buffer_from_data<T>(&self, data: T, buffer_usage: BufferUsage, memory_usage: MemoryUsage) -> Subbuffer<T>
        where
            T: BufferContents,
    {
        use vulkano::memory::allocator::{AllocationCreateInfo};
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
        ).expect("failed to create compute pipeline");


        return compute_pipeline;

    }

    pub fn create_descriptor_set(&self, compute_pipeline: Arc<ComputePipeline>, buffer: Subbuffer<impl ?Sized>)
        -> Arc<PersistentDescriptorSet<StandardDescriptorSetAlloc>> {

        let pipeline_layout = compute_pipeline.layout();
        let descriptor_set_layouts = pipeline_layout.set_layouts();

        let descriptor_set_layout_index = 0;
        let descriptor_set_layout = descriptor_set_layouts
            .get(descriptor_set_layout_index)
            .unwrap();
        PersistentDescriptorSet::new(
            &self.descriptor_set_allocator,
            descriptor_set_layout.clone(),
            [WriteDescriptorSet::buffer(0, buffer.clone())], // 0 is the binding
        )
            .unwrap()
    }

    fn create_command_buffer_builder(&self) -> AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>{
        AutoCommandBufferBuilder::primary(
            &self.command_buffer_allocator,
            self.queue.queue_family_index(),
            CommandBufferUsage::MultipleSubmit,
        )
            .unwrap()
    }

    pub fn dispatch(&mut self, descriptor_set: Arc<PersistentDescriptorSet>,
                    compute_pipeline: Arc<ComputePipeline>, worker_count_1d: u32) ->
        FenceSignalFuture<CommandBufferExecFuture<NowFuture>>{
        let work_group_counts = [worker_count_1d, 1, 1];

        let mut command_buffer = self.create_command_buffer_builder();
            command_buffer.bind_pipeline_compute(compute_pipeline.clone())
            .bind_descriptor_sets(PipelineBindPoint::Compute, compute_pipeline.layout().clone(), 0 as u32, descriptor_set,)
            .dispatch(work_group_counts)
            .unwrap();

        let command_buffer = command_buffer.build().unwrap();

        sync::now(self.device.clone())
            .then_execute(self.queue.clone(),
                          command_buffer)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap()
    }
}

fn main() {
    let mut engine: Engine = Engine::new();

    mod cs {
        vulkano_shaders::shader! {
            path: "shader.compute",
            ty: "compute"
        }
    }
    let compute_pipeline = engine.create_pipeline(cs::load(engine.device.clone())
        .expect("failed to create shader module"));

    let data_iter = 0..65536u32;
    let data_buffer = engine.create_buffer_from_iter(data_iter);

    let descriptor_set = engine.create_descriptor_set(compute_pipeline.clone(), data_buffer.clone());

    engine.dispatch(descriptor_set, compute_pipeline, 1024).wait(None).unwrap();

    let content = data_buffer.read().unwrap();
    for (n, val) in content.iter().enumerate() {
        assert_eq!(*val, n as u32 * 12);
    }

    println!("Everything succeeded!");
}
