//! Library to simplify compute shader readbacks.

use std::marker::PhantomData;

use bevy::{
    app::{App, Plugin, Startup},
    ecs::{
        component::Component,
        entity::Entity,
        query::With,
        system::{Commands, Query, Res},
    },
    render::gpu_readback::Readback,
    state::state::OnEnter,
};

use crate::compute::{ComputeNodeState, ComputeNodeStatus};
pub use crate::compute::{ComputeShader, ComputeShaderPlugin};

mod compute;

pub struct ComputeShaderReadbackPlugin<S: ComputeShader> {
    pub _marker: PhantomData<S>,
}
impl<S: ComputeShader> Default for ComputeShaderReadbackPlugin<S> {
    fn default() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}
impl<S: ComputeShader> Plugin for ComputeShaderReadbackPlugin<S> {
    fn build(&self, app: &mut App) {
        app.add_systems(
            OnEnter(ComputeNodeState::<S>::from(ComputeNodeStatus::Ready)),
            ComputeShaderReadback::<S>::on_shader_ready,
        )
        .add_systems(
            OnEnter(ComputeNodeState::<S>::from(ComputeNodeStatus::Completed)),
            ComputeShaderReadback::<S>::on_shader_complete,
        )
        .add_systems(Startup, ComputeShaderReadback::<S>::spawn);
    }
}

/// Component that receives readback events from the compute shader.
#[derive(Component)]
pub struct ComputeShaderReadback<S: ComputeShader> {
    pub _marker: PhantomData<S>,
}
impl<S: ComputeShader> Default for ComputeShaderReadback<S> {
    fn default() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}
impl<S: ComputeShader> ComputeShaderReadback<S> {
    /// Spawn the readback observer on startup.
    fn spawn(mut commands: Commands) {
        commands.spawn(Self::default()).observe(S::on_readback);
    }
    /// Insert GPU readback component only when the shader is ready.
    fn on_shader_ready(
        mut commands: Commands,
        compute_shader: Res<S>,
        mut compute_shader_readbacks: Query<Entity, With<Self>>,
    ) {
        for entity in compute_shader_readbacks.iter_mut() {
            if let Some(readback) = compute_shader.readback() {
                commands.entity(entity).insert(readback);
            }
        }
    }
    /// Disable the shader when it's done.
    fn on_shader_complete(
        mut commands: Commands,
        mut compute_shader_readbacks: Query<Entity, With<Self>>,
    ) {
        for entity in compute_shader_readbacks.iter_mut() {
            commands.entity(entity).remove::<Readback>();
        }
    }
}
