"""tractor.cluster maps launch's flags to the overrides modal_train.py builds."""

import argparse

from tractor import cluster


def _parse(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    cluster._train_parser(sub)
    return ap.parse_args(["train", "--name", "x", *argv])


def test_zero2_dst2_flags():
    a = _parse(["--steps", "5000", "--lr", "1e-4", "--length-buckets", "4",
                "--fixed-shapes", "--cuda-graphs", "--rollout-forwards", "compiled",
                "--bury-policy", "--bury-samples", "4", "--no-bury-scale-minibatch",
                "--bury-reward", "playout", "--bury-landlords", "512",
                "--distill-paths", "/d/*.npz", "--distill-lr", "1e-4", "--distill-steps", "8",
                # dst2 distilled one-hot labels; soft is the default since 2026-11-25.
                "--distill-target", "choice"])
    o = cluster.train_overrides(a)
    assert o["ppo"]["lr"] == 1e-4 and o["ppo"]["length_buckets"] == 4
    assert o["ppo"]["cuda_graphs"] and o["ppo"]["fixed_shapes"] and not o["ppo"]["compile"]
    assert o["ppo"]["target_kl"] is None and "minibatch" not in o["ppo"]
    assert o["rollout_forwards"] == "compiled"
    assert o["declare"] == {"hands_per_step": 1024, "bury_samples": 4,
                            "bury_scale_minibatch": False, "bury_reward": "playout",
                            "bury_landlords": 512, "declare_reward": "critic"}
    assert o["distill"] == {"paths": "/d/*.npz", "coef": 1.0, "lr": 1e-4, "steps": 8,
                            "minibatch": 512, "reload_every": 0, "window_rows": 0}
    assert o["bury_policy"] and o["buffer_capacity"] == 1024 * 100


def test_live_distill_flags():
    o = cluster.train_overrides(_parse([
        "--distill-paths", "/d/s*.npz", "--distill-reload-every", "25",
        "--distill-window-rows", "200000", "--distill-max-age", "150"]))
    assert o["distill"]["reload_every"] == 25 and o["distill"]["window_rows"] == 200000
    assert o["distill"]["max_age"] == 150
    # Unset, the key is absent: a run without it keeps its config as before.
    o = cluster.train_overrides(_parse(["--distill-paths", "/d/s*.npz",
                                        "--distill-reload-every", "25"]))
    assert "max_age" not in o["distill"]


def test_soft_target_flags():
    o = cluster.train_overrides(_parse(["--distill-paths", "/d/s*.npz",
                                        "--distill-target", "soft", "--distill-tau", "2.5"]))
    assert o["distill"]["target"] == "soft" and o["distill"]["tau"] == 2.5
    # A soft target at a temperature of zero is refused.
    try:
        cluster.train_overrides(_parse(["--distill-paths", "/d/s*.npz",
                                        "--distill-target", "soft", "--distill-tau", "0"]))
    except SystemExit:
        pass
    else:
        raise AssertionError("soft at --distill-tau 0 was accepted")
    # Unset: soft at tau 2, the default since 2026-11-25.
    o = cluster.train_overrides(_parse(["--distill-paths", "/d/s*.npz"]))
    assert o["distill"]["target"] == "soft" and o["distill"]["tau"] == 2.0
    # "choice" keeps the keys absent: one-hot, as every run before.
    o = cluster.train_overrides(_parse(["--distill-paths", "/d/s*.npz",
                                        "--distill-target", "choice"]))
    assert "target" not in o["distill"] and "tau" not in o["distill"]


def test_league_flags():
    o = cluster.train_overrides(_parse(["--league-paths", "a.pt,b.pt", "--league-frac", "0.25"]))
    assert o["league"] == {"paths": ["a.pt", "b.pt"], "frac": 0.25}
    assert "league" not in cluster.train_overrides(_parse([]))


def test_belief_coef_flag():
    assert cluster.train_overrides(_parse(["--belief-coef", "0.5"]))["ppo"]["belief_coef"] == 0.5
    assert cluster.train_overrides(_parse(["--belief-coef", "0"]))["ppo"]["belief_coef"] == 0.0
    # Unset, PPOConfig's own default stands.
    assert "belief_coef" not in cluster.train_overrides(_parse([]))["ppo"]


def test_critic_warmup_flags():
    o = cluster.train_overrides(_parse(["--arch", "v5-cards", "--critic-warmup-rounds", "100"]))
    assert o["model"]["critic_kind"] == "cards" and "ffn" not in o["model"]
    assert o["critic_warmup"] == {"rounds": 100, "lr": 3e-4, "minibatch": 256, "passes": 1}
    # Unset, the key is absent: a run without it keeps its config as before.
    assert "critic_warmup" not in cluster.train_overrides(_parse([]))


def test_bakeoff_flags():
    ap = argparse.ArgumentParser()
    cluster._bakeoff_parser(ap.add_subparsers(dest="cmd"))
    a = ap.parse_args(["bakeoff", "--checkpoint", "c.pt", "--out", "o.json"])
    assert a.arms.split(",") == ["v5", "flat", "cards-128", "cards-gelu-128"]
    assert a.rounds == 8 and a.epochs == 4


def test_search_world_prior_flags():
    from tractor.eval.search import WORLD_PRIORS

    assert cluster.WORLD_PRIORS == WORLD_PRIORS
    ap = argparse.ArgumentParser()
    cluster._eval_parser(ap.add_subparsers(dest="cmd"))
    base = ["eval", "--checkpoint", "c.pt", "--out", "o.jsonl"]
    assert cluster.eval_search(ap.parse_args(base)) is None
    # Uniform worlds leave the key out, so earlier search records still match.
    plain = cluster.eval_search(ap.parse_args([*base, "--search-worlds", "8"]))
    assert plain == {"worlds": 8, "top_k": 3, "extra_tricks": 0, "confident": 0.9}
    s = cluster.eval_search(ap.parse_args([*base, "--search-worlds", "8",
                                           "--search-world-prior", "belief"]))
    assert s["world_prior"] == "belief"
    for make, argv in ((cluster._gen_parser, ["gen", "--checkpoint", "c", "--out-dir", "d"]),
                       (cluster._follow_parser, ["follow", "--run-dir", "r", "--out-dir", "o"])):
        ap = argparse.ArgumentParser()
        make(ap.add_subparsers(dest="cmd"))
        assert ap.parse_args(argv).world_prior == "uniform"
        assert ap.parse_args([*argv, "--world-prior", "belief"]).world_prior == "belief"


def test_follow_initial_checkpoint_flag():
    ap = argparse.ArgumentParser()
    cluster._follow_parser(ap.add_subparsers(dest="cmd"))
    base = ["follow", "--run-dir", "r", "--out-dir", "o"]
    assert ap.parse_args(base).initial_checkpoint == ""
    assert ap.parse_args([*base, "--initial-checkpoint", "auto"]).initial_checkpoint == "auto"
    assert not ap.parse_args(base).agree and ap.parse_args([*base, "--agree"]).agree
    assert not ap.parse_args(base).cleanup and ap.parse_args([*base, "--cleanup"]).cleanup


def test_seed_flag():
    # Unset, the key is absent and TrainConfig keeps the seed every run used.
    assert "seed" not in cluster.train_overrides(_parse([]))
    assert cluster.train_overrides(_parse(["--seed", "2"]))["seed"] == 2


def test_defaults_and_v6():
    o = cluster.train_overrides(_parse(["--arch", "v6"]))
    assert o["rollout_forwards"] == "eager" and o["distill"] == {} and o["bury_train"] == {}
    assert o["model"]["ffn"] == "swiglu"


def test_milestones(tmp_path):
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    for s in (125, 250):
        (ck / f"step_{s:07d}.pt").write_bytes(b"x")
        cluster._keep_milestone(ck / f"step_{s:07d}.pt", tmp_path / "milestones", 250)
    assert [p.name for p in (tmp_path / "milestones").iterdir()] == ["step_0000250.pt"]
