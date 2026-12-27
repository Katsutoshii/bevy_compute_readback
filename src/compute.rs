use std::{
    fmt::Debug,
    hash::{Hash, Hasher},
    marker::PhantomData,
};

use bevy::{
    app::{App, Plugin},
    asset::{DirectAssetAccessExt, Handle},
    ecs::{
        component::Mutable,
        resource::Resource,
        schedule::{
            IntoScheduleConfigs, SystemCondition,
            common_conditions::{
                not, resource_changed, resource_exists, resource_exists_and_changed,
            },
        },
        system::{Commands, Res, ResMut, StaticSystemParam},
        world::{FromWorld, World},
    },
    material::AlphaMode,
    math::UVec3,
    render::{
        ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems,
        extract_resource::{ExtractResource, ExtractResourcePlugin, extract_resource},
        material_bind_groups::FallbackBuffer,
        render_asset::RenderAssets,
        render_resource::{
            AsBindGroup, BindGroup, BindGroupLayoutDescriptor, CachedComputePipelineId,
            CachedPipelineState, ComputePassDescriptor, ComputePipelineDescriptor, PipelineCache,
        },
        renderer::{RenderContext, RenderDevice, RenderGraph, RenderGraphSystems},
        storage::GpuShaderBuffer,
    },
    shader::{Shader, ShaderDefVal, ShaderRef},
    state::{
        app::AppExtStates,
        state::{NextState, OnEnter, States},
    },
    utils::default,
};

/// Plugin to create all the required systems for using a custom compute shader.
pub struct ComputeShaderPlugin<S: ComputeShader> {
    /// Limit on how many times the shader can run.
    /// A limit of 0 means the shasder will run indefinitely.
    pub limit: usize,
    pub _marker: PhantomData<S>,
}
impl<S: ComputeShader> Default for ComputeShaderPlugin<S> {
    fn default() -> Self {
        Self {
            limit: 0,
            _marker: PhantomData,
        }
    }
}
impl<S: ComputeShader> Plugin for ComputeShaderPlugin<S> {
    fn build(&self, app: &mut App) {
        app.init_resource::<S>()
            .add_plugins(ExtractResourcePlugin::<S>::default())
            .init_state::<ComputeNodeState<S>>();
    }

    fn finish(&self, app: &mut App) {
        // Add the compute shader resources and systems to the render app.
        let render_app = app.sub_app_mut(RenderApp);
        render_app
            .init_resource::<ComputePipeline<S>>()
            .init_resource::<ComputeNodeState<S>>()
            .insert_resource(ComputeNode::<S> {
                limit: self.limit,
                ..default()
            })
            .add_systems(
                ExtractSchedule,
                ComputeNode::<S>::reset_on_change
                    .run_if(resource_exists_and_changed::<S>)
                    .after(extract_resource::<S, RenderApp, _>),
            )
            .add_systems(
                ExtractSchedule,
                ComputeNodeState::<S>::extract_to_main
                    .run_if(resource_changed::<ComputeNodeState<S>>),
            )
            .add_systems(
                Render,
                S::prepare_bind_group
                    .in_set(RenderSystems::PrepareBindGroups)
                    .run_if(
                        not(resource_exists::<ComputeShaderBindGroup<S>>)
                            .or_else(resource_changed::<S>),
                    ),
            )
            .add_systems(
                RenderGraph,
                ComputeNode::<S>::update.in_set(RenderGraphSystems::Begin),
            );
    }
}

/// Trait to implement for a custom compute shader.
pub trait ComputeShader:
    AsBindGroup
    + Clone
    + Debug
    + FromWorld
    + ExtractResource<RenderApp>
    + Resource<Mutability = Mutable>
{
    /// Get a unique name for this class.
    fn unique_name() -> &'static str {
        std::any::type_name::<Self>()
    }
    /// Asset path or handle to the shader.
    fn compute_shader() -> ShaderRef;
    /// Workgroup size. Must be the same across all instances.
    fn workgroup_size() -> UVec3;
    /// Workgroup count.
    fn workgroup_count(&self) -> UVec3;
    /// Alpha mode.
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
    /// Optional bind group preparation.
    fn prepare_bind_group(
        mut commands: Commands,
        pipeline: Res<ComputePipeline<Self>>,
        pipeline_cache: Res<PipelineCache>,
        render_device: Res<RenderDevice>,
        fallback_buffer: Res<FallbackBuffer>,
        shader_buffer_assets: Res<RenderAssets<GpuShaderBuffer>>,
        input: Res<Self>,
        param: StaticSystemParam<<Self as AsBindGroup>::Param>,
    ) {
        let bind_group = input
            .as_bind_group(
                &pipeline.resources.layout,
                &render_device,
                &pipeline_cache,
                &fallback_buffer,
                &shader_buffer_assets,
                &mut param.into_inner(),
            )
            .unwrap();
        commands.insert_resource(ComputeShaderBindGroup::<Self> {
            bind_group: bind_group.bind_group,
            _marker: PhantomData,
        });
    }
    /// Returns a condition for reacting to when the compute shader is ready to run.
    fn on_ready() -> OnEnter<ComputeNodeState<Self>> {
        OnEnter(ComputeNodeState::<Self>::from(ComputeNodeStatus::Running))
    }
    /// Returns a condition for reacting to when the compute shader is complete.
    fn on_complete() -> OnEnter<ComputeNodeState<Self>> {
        OnEnter(ComputeNodeState::<Self>::from(ComputeNodeStatus::Complete))
    }
}

/// Stores prepared bind group data for the compute shader.
#[derive(Resource)]
pub struct ComputeShaderBindGroup<S: ComputeShader> {
    pub bind_group: BindGroup,
    pub _marker: PhantomData<S>,
}

/// Enum representing possible compute node states.
#[derive(Default, Copy, Clone, PartialEq, Eq, Debug, Hash)]
pub enum ComputeNodeStatus {
    #[default]
    Loading,
    Running,
    Complete,
    Error,
}
/// Tracks compute node state.
/// In render world, this is stored as a resource which is later extracted to main.
/// In main world, this is a state so systems can react to state entry.
#[derive(States, Resource, Clone, Copy, Debug)]
pub struct ComputeNodeState<S: ComputeShader> {
    status: ComputeNodeStatus,
    _marker: PhantomData<S>,
}
impl<S: ComputeShader> Hash for ComputeNodeState<S> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.status.hash(state);
    }
}
impl<S: ComputeShader> PartialEq for ComputeNodeState<S> {
    fn eq(&self, other: &Self) -> bool {
        self.status == other.status
    }
}
impl<S: ComputeShader> Eq for ComputeNodeState<S> {}
impl<S: ComputeShader> From<ComputeNodeStatus> for ComputeNodeState<S> {
    fn from(value: ComputeNodeStatus) -> Self {
        Self {
            status: value,
            _marker: PhantomData,
        }
    }
}
impl<S: ComputeShader> Default for ComputeNodeState<S> {
    fn default() -> Self {
        Self {
            status: ComputeNodeStatus::default(),
            _marker: PhantomData,
        }
    }
}
impl<S: ComputeShader> ComputeNodeState<S> {
    /// Extracts compute node state resource into a state
    /// that systems can react to in the main world.
    fn extract_to_main(compute_state: Res<ComputeNodeState<S>>, mut world: ResMut<MainWorld>) {
        world
            .resource_mut::<NextState<ComputeNodeState<S>>>()
            .set(compute_state.clone());
    }
}

struct ComputePipelineResources<S: ComputeShader> {
    pub layout: BindGroupLayoutDescriptor,
    pipeline: CachedComputePipelineId,
    _marker: PhantomData<S>,
}
impl<S: ComputeShader> ComputePipelineResources<S> {
    pub fn new(
        shader: Handle<Shader>,
        workgroup_size: UVec3,
        layout: BindGroupLayoutDescriptor,
        pipeline_cache: &PipelineCache,
    ) -> Self {
        let shader_defs = vec![
            ShaderDefVal::UInt("WORKGROUP_SIZE_X".into(), workgroup_size.x),
            ShaderDefVal::UInt("WORKGROUP_SIZE_Y".into(), workgroup_size.y),
            ShaderDefVal::UInt("WORKGROUP_SIZE_Z".into(), workgroup_size.z),
        ];
        let pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(S::unique_name().into()),
            layout: vec![layout.clone()],
            shader: shader.clone(),
            shader_defs: shader_defs.clone(),
            entry_point: Some("main".into()),
            zero_initialize_workgroup_memory: true,
            ..default()
        });
        Self {
            layout,
            pipeline,
            _marker: PhantomData,
        }
    }
}

/// Defines the pipeline for the compute shader.
#[derive(Resource)]
pub struct ComputePipeline<S: ComputeShader> {
    resources: ComputePipelineResources<S>,
}
impl<S: ComputeShader> FromWorld for ComputePipeline<S> {
    fn from_world(world: &mut World) -> Self {
        let render_device = world.resource::<RenderDevice>();
        let shader_ref = match S::compute_shader() {
            ShaderRef::Default => panic!("Must define compute_shader."),
            ShaderRef::Handle(handle) => handle,
            ShaderRef::Path(path) => world.load_asset(path),
        };
        Self {
            resources: ComputePipelineResources::<S>::new(
                shader_ref,
                S::workgroup_size(),
                S::bind_group_layout_descriptor(render_device),
                world.resource::<PipelineCache>(),
            ),
        }
    }
}

/// The node that will execute the compute shader.
/// Updates `ComputeNodeState<S>` in the `RenderWorld`.
#[derive(Resource)]
struct ComputeNode<S: ComputeShader> {
    /// Current status of the compute node.
    status: ComputeNodeStatus,
    /// Count of how many times this compute node has run.
    count: usize,
    /// Limit to the number of times the compute node can run.
    limit: usize,
    _marker: PhantomData<S>,
}
impl<S: ComputeShader> Default for ComputeNode<S> {
    fn default() -> Self {
        Self {
            status: ComputeNodeStatus::default(),
            count: 0,
            limit: 0,
            _marker: PhantomData,
        }
    }
}
impl<S: ComputeShader> ComputeNode<S> {
    /// When the input shader is changed, reset.
    fn reset_on_change(mut state: ResMut<ComputeNodeState<S>>, mut node: ResMut<Self>) {
        node.status = ComputeNodeStatus::Loading;
        *state = ComputeNodeState {
            status: ComputeNodeStatus::Loading,
            ..Default::default()
        };
    }
    /// Check pipeline load state.
    fn next_status(
        &mut self,
        pipeline: &ComputePipeline<S>,
        pipeline_cache: &PipelineCache,
    ) -> ComputeNodeStatus {
        let pipeline_state = pipeline_cache.get_compute_pipeline_state(pipeline.resources.pipeline);
        match pipeline_state {
            CachedPipelineState::Creating(_) | CachedPipelineState::Queued => {
                return ComputeNodeStatus::Loading;
            }
            CachedPipelineState::Err(_) => {
                return ComputeNodeStatus::Error;
            }
            _ => {}
        }
        match self.status {
            ComputeNodeStatus::Loading => ComputeNodeStatus::Running,
            ComputeNodeStatus::Running => {
                self.count += 1;
                if self.limit > 0 && self.count > self.limit {
                    ComputeNodeStatus::Complete
                } else {
                    ComputeNodeStatus::Running
                }
            }
            _ => ComputeNodeStatus::Error,
        }
    }
    /// Run the compute node.
    fn update(
        shader: Res<S>,
        pipeline: Res<ComputePipeline<S>>,
        pipeline_cache: Res<PipelineCache>,
        bind_group: Res<ComputeShaderBindGroup<S>>,
        mut node: ResMut<Self>,
        mut state: ResMut<ComputeNodeState<S>>,
        mut ctx: RenderContext,
    ) {
        let next_status = node.next_status(&pipeline, &pipeline_cache);
        if node.status != next_status {
            node.status = next_status;
            state.status = next_status;
        }
        match node.status {
            ComputeNodeStatus::Running => {
                if let Some(pipeline) =
                    pipeline_cache.get_compute_pipeline(pipeline.resources.pipeline)
                {
                    let workgroup_count = shader.workgroup_count();
                    let mut pass =
                        ctx.command_encoder()
                            .begin_compute_pass(&ComputePassDescriptor {
                                label: Some(S::unique_name()),
                                ..Default::default()
                            });
                    pass.set_bind_group(0, &bind_group.bind_group, &[]);
                    pass.set_pipeline(pipeline);
                    pass.dispatch_workgroups(
                        workgroup_count.x,
                        workgroup_count.y,
                        workgroup_count.z,
                    );
                }
            }
            _ => {}
        }
    }
}
