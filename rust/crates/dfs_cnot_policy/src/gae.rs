use crate::rollout::Rollout;

pub fn compute_gae(buf: &Rollout, gamma: f32, lambda: f32) -> (Vec<f32>, Vec<f32>) {
    
    let n = buf.rewards.len();
    let mut advantages = vec![0.0; n];
    let mut gae = 0.0;

    for t in (0..n).rev() {
        let next_value = if t+1 <n {buf.values[t+1]} else {buf.last_value};
        let not_done = if buf.dones[t] {0.0} else {1.0};
        let delta = buf.rewards[t] + gamma*next_value*not_done - buf.values[t];
        gae = delta + gamma*lambda*not_done*gae;
        advantages[t] = gae;
    }
    let returns = advantages.iter().zip(&buf.values).map(|(a,v)| a+v).collect();

    (advantages, returns)
}