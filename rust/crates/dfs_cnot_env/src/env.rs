use crate::{
    transition,
    action::Action,
    observation::Observation,
    operation::Coupling,
    reward::Target,
    state::{
        LogicalQubit,
        State,
    }
};

pub struct EnvConfig {
    pub logical_qubits: [LogicalQubit; 2],
    pub max_pulses: usize,
    pub target: Target,
}

impl EnvConfig {
    pub fn fong_wandzura() -> Self {
        Self {
            logical_qubits: [LogicalQubit::new(Coupling::S23, 1, -1), LogicalQubit::new(Coupling::S12, 1, -1)],
            max_pulses: 22,
            target: Target::fong_wandzura(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct StepResult {
    pub observation: Observation,
    pub reward: f64,
    pub done: bool,
}

pub struct Env {
    pub config: EnvConfig,
    pub state: State,
}

impl Env {
    pub fn new (config: EnvConfig) -> Self {
        let state = State::initial(config.logical_qubits, config.max_pulses);
        Self{config, state}
    }

    pub fn reset(&mut self) -> Observation {
        self.state = State::initial(self.config.logical_qubits, self.config.max_pulses);
        Observation::new(&self.state)
    }

    pub fn step(&mut self, action: Action) -> StepResult {
        let t = transition::step(&self.state, action, &self.config.target);
        self.state = t.next;
        StepResult { observation: Observation::new(&self.state), reward: t.reward, done: t.done }
    }
}