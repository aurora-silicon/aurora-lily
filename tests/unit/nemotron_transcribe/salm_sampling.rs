use super::*;

#[test]
fn matches_standard_mt_and_libstdcpp_double_draws() {
    let mut rng = Mt19937::new(5489);
    assert_eq!(rng.next(), 3499211612);
    assert_eq!(rng.next(), 581869302);
    for _ in 3..10000 {
        rng.next();
    }
    assert_eq!(rng.next(), 4123659995);
    let mut rng = Mt19937::new(42);
    assert_eq!(rng.uniform(), 0.796542984287846);
    assert_eq!(rng.uniform(), 0.18343478789336848);
}

#[test]
fn greedy_and_sampling_respect_mask_and_precision() {
    let mut greedy = Sampler::new(&SpeechOptions::default()).unwrap();
    assert_eq!(greedy.pick(&mut [3., 1., 1.001], &[0]).unwrap(), 1);
    assert!(greedy.pick(&mut [3.], &[0]).is_err());
    let mut draw = Sampler { temperature: 0.5, rng: Some(Mt19937::new(42)) };
    assert_eq!(draw.pick(&mut [1., 1., 3., 1., 1.], &[2]).unwrap(), 4);
    assert_eq!(draw.pick(&mut [1., 1., 3., 1., 1.], &[2]).unwrap(), 0);
}
