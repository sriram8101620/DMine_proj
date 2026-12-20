use crate::action::{Action, Gate};
use crate::state::State;
use crate::reward::{fidelity, Target};

#[derive(Debug, Clone)]
pub struct Transition {
    pub next: State,
    pub reward: f64,
    pub done: bool,
}

pub fn step(state: &State, action: Action, target: &Target) -> Transition {
    match action {
        Action::ApplyGate(gate) => {
            assert!(state.n_pulses() < state.max_pulses, "episode already has its {} pulses", state.max_pulses);
            assert!(state.allowed_pairs()[gate.pair()], "pair {} repeats the previous pulse", gate.pair());
            let next = apply_gate(state, gate);
            let done = next.n_pulses() == next.max_pulses;
            let reward = if done { fidelity(&next, target) } else { 0.0 };
            Transition { next, reward, done }
        }
    }
}

fn apply_gate(state: &State, gate: Gate) -> State {
    let mut circuit_sequence = state.circuit_sequence.clone();
    circuit_sequence.push(gate);
    State {
        logical_qubits: state.logical_qubits,
        unitary: &gate.unitary() * &state.unitary,
        circuit_sequence,
        max_pulses: state.max_pulses,
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::Matrix;
    use crate::action::Gate;
    use crate::operation::Coupling;
    use crate::state::LogicalQubit;

    fn initial() -> State {
        State::initial([LogicalQubit::new(Coupling::S23, 1, 1), LogicalQubit::new(Coupling::S12, 1, -1)], 22)
    }

    fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
        let mut m: f64 = 0.0;
        for r in 0..a.nrows() { for c in 0..a.ncols() { m = m.max((a[(r, c)] - b[(r, c)]).norm()); } }
        m
    }

    #[test]
    fn apply_gate_order() {
        let (g1, g2) = (Gate::new(0, 0.3), Gate::new(1, -0.7));
        let s1 = step(&initial(), Action::ApplyGate(g1), &Target::identity());
        let s2 = step(&s1.next, Action::ApplyGate(g2), &Target::identity());
        assert!(!s1.done && !s2.done);
        assert_eq!(s2.next.circuit_sequence, &[g1, g2]);
        let expected = &g2.unitary() * &g1.unitary();
        let wrong = &g1.unitary() * &g2.unitary();
        assert!(max_abs_diff(&s2.next.unitary, &expected) < 1e-12);
        assert!(max_abs_diff(&expected, &wrong) > 1e-3);
    }

    #[test]
    fn last_pulse_reward() {
        let target = Target::identity();
        let mut t = Transition { next: State { max_pulses: 4, ..initial() }, reward: 0.0, done: false };
        for (pair, p) in [(1, 0.5), (3, 0.7), (1, -0.5), (3, -0.7)] {
            assert!(!t.done && t.reward == 0.0);
            t = step(&t.next, Action::ApplyGate(Gate::new(pair, p)), &target);
        }
        assert!(t.done);
        assert!((t.reward - 1.0).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "already has its")]
    fn pulse_after_last_panics() {
        let state = State { max_pulses: 1, ..initial() };
        let last = step(&state, Action::ApplyGate(Gate::new(0, 0.5)), &Target::identity());
        step(&last.next, Action::ApplyGate(Gate::new(1, 0.5)), &Target::identity());
    }

    #[test]
    #[should_panic(expected = "repeats the previous pulse")]
    fn repeat_pair_panics() {
        let first = step(&initial(), Action::ApplyGate(Gate::new(2, 0.5)), &Target::identity());
        step(&first.next, Action::ApplyGate(Gate::new(2, -0.3)), &Target::identity());
    }

    #[test]
    fn mask_last_pair() {
        let first = step(&initial(), Action::ApplyGate(Gate::new(2, 0.5)), &Target::identity());
        assert_eq!(initial().allowed_pairs(), [true; 5]);
        assert_eq!(first.next.allowed_pairs(), [true, true, false, true, true]);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn pair_out_of_range_panics() {
        step(&initial(), Action::ApplyGate(Gate::new(5, 0.5)), &Target::identity());
    }
}
