
import math

import torch
import torch.nn.functional as F

from models.prototype.semantic_discrimination import (
    ForegroundBackgroundSemanticDiscrimination
)


# ==========================================
# Global configuration
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TEMPERATURE = 0.10
EPS = 1e-6
ATOL = 1e-5

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ==========================================
# 1. Build synthetic test data
# ==========================================

def build_test_data():

    # B = 1, D = 4, H = 2, W = 4

    tokens = torch.tensor(
        [
            [
                [0.8, 0.1, 0.4, 0.1],
                [0.6, 0.2, 0.5, 0.1],
                [0.2, 0.1, 0.8, 0.1],
                [0.3, 0.2, 0.7, 0.1],
            ],
            [
                [0.2, 0.3, 0.7, 0.2],
                [0.4, 0.1, 0.6, 0.2],
                [0.5, 0.2, 0.5, 0.1],
                [0.4, 0.3, 0.4, 0.2],
            ],
        ],
        dtype=torch.float32,
        device=DEVICE
    )

    ir_features = (
        tokens.permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
        .requires_grad_(True)
    )

    fg_prototypes = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
        ],
        dtype=torch.float32,
        device=DEVICE,
        requires_grad=True
    )

    bg_prototypes = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.9, 0.1],
            [0.0, 0.1, 0.8, 0.1],
        ],
        dtype=torch.float32,
        device=DEVICE,
        requires_grad=True
    )

    fg_mask = torch.tensor(
        [
            [
                [True, True, False, False],
                [False, False, False, False],
            ]
        ],
        dtype=torch.bool,
        device=DEVICE
    )

    bg_mask = torch.tensor(
        [
            [
                [False, False, True, True],
                [True, True, False, False],
            ]
        ],
        dtype=torch.bool,
        device=DEVICE
    )

    fg_weights = torch.tensor(
        [
            [
                [0.9, 0.8, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
        device=DEVICE,
        requires_grad=True
    )

    bg_weights = torch.tensor(
        [
            [
                [0.0, 0.0, 0.9, 0.8],
                [0.7, 0.9, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
        device=DEVICE,
        requires_grad=True
    )

    mining_results = {
        "fg_mask": fg_mask,
        "bg_mask": bg_mask,
        "uncertain_mask": ~(fg_mask | bg_mask),
        "fg_weights": fg_weights,
        "bg_weights": bg_weights,
    }

    return (
        ir_features,
        fg_prototypes,
        bg_prototypes,
        mining_results
    )


# ==========================================
# 2. Initialize FGSD module
# ==========================================

def build_discriminator(loss_mode="global"):

    discriminator = (
        ForegroundBackgroundSemanticDiscrimination(
            discrimination_temperature=TEMPERATURE,
            eps=EPS,
            loss_mode=loss_mode
        ).to(DEVICE)
    )

    return discriminator


# ==========================================
# 3. Numerical assertion
# ==========================================

def assert_close(actual, expected, name):

    if isinstance(actual, torch.Tensor):
        actual = actual.detach().item()

    if isinstance(expected, torch.Tensor):
        expected = expected.detach().item()

    assert math.isclose(
        float(actual),
        float(expected),
        rel_tol=1e-5,
        abs_tol=ATOL
    ), (
        f"{name} mismatch: "
        f"actual={actual}, expected={expected}"
    )


# ==========================================
# Test 1: Basic forward
# ==========================================

def test_basic_forward():

    print("\n[Test 1] Basic forward")

    for mode in ["global", "balanced"]:

        data = build_test_data()

        discriminator = build_discriminator(mode)

        results = discriminator(*data)

        loss_fb = results["loss_fb"]

        assert loss_fb.ndim == 0
        assert torch.isfinite(loss_fb).item()
        assert loss_fb.requires_grad
        assert loss_fb.item() >= 0

        assert results["num_fg_tokens"] == 2
        assert results["num_bg_tokens"] == 4
        assert results["num_reliable_tokens"] == 6

        assert results["loss_mode"] == mode

        assert 0 <= results["mean_fg_probability"] <= 1
        assert 0 <= results["mean_bg_probability"] <= 1

        print(f"Mode: {mode}")
        print("Loss:", loss_fb.item())
        print("FG tokens:", results["num_fg_tokens"])
        print("BG tokens:", results["num_bg_tokens"])
        print(
            "FG probability:",
            results["mean_fg_probability"]
        )
        print(
            "BG probability:",
            results["mean_bg_probability"]
        )

    print("PASS")


# ==========================================
# Test 2: Manual probability and loss
# ==========================================

def test_manual_calculation():

    print("\n[Test 2] Manual probability and loss")

    (
        ir_features,
        fg_prototypes,
        bg_prototypes,
        mining_results
    ) = build_test_data()

    fg_mask = mining_results["fg_mask"]
    bg_mask = mining_results["bg_mask"]

    reliable_mask = fg_mask | bg_mask

    with torch.no_grad():

        features = (
            ir_features.permute(0, 2, 3, 1)
            [reliable_mask]
        )

        features = F.normalize(
            features, p=2, dim=1
        )

        fg_proto = F.normalize(
            fg_prototypes, p=2, dim=1
        )

        bg_proto = F.normalize(
            bg_prototypes, p=2, dim=1
        )

        fg_similarity = (
            features @ fg_proto.T
        ).clamp(-1.0, 1.0)

        bg_similarity = (
            features @ bg_proto.T
        ).clamp(-1.0, 1.0)

        fg_response = torch.exp(
            fg_similarity / TEMPERATURE
        ).mean(dim=1)

        bg_response = torch.exp(
            bg_similarity / TEMPERATURE
        ).mean(dim=1)

        fg_probability = (
            fg_response
            / (fg_response + bg_response)
        )

        bg_probability = (
            bg_response
            / (fg_response + bg_response)
        )

        labels = fg_mask[
            reliable_mask
        ].float()

        weights = torch.where(
            fg_mask,
            mining_results["fg_weights"],
            mining_results["bg_weights"]
        )[reliable_mask]

        token_loss = -(
            labels * fg_probability.log()
            + (1.0 - labels)
            * bg_probability.log()
        )

        weighted_loss = weights * token_loss

        manual_global = (
            weighted_loss.sum()
            / (weights.sum() + EPS)
        )

        fg_selected = labels == 1
        bg_selected = labels == 0

        manual_fg = (
            weighted_loss[fg_selected].sum()
            / (
                weights[fg_selected].sum()
                + EPS
            )
        )

        manual_bg = (
            weighted_loss[bg_selected].sum()
            / (
                weights[bg_selected].sum()
                + EPS
            )
        )

        manual_balanced = (
            manual_fg + manual_bg
        ) / 2.0

    for mode in ["global", "balanced"]:

        discriminator = build_discriminator(mode)

        results = discriminator(
            ir_features,
            fg_prototypes,
            bg_prototypes,
            mining_results
        )

        assert torch.allclose(
            results["fg_probabilities"],
            fg_probability,
            atol=ATOL
        )

        assert torch.allclose(
            results["bg_probabilities"],
            bg_probability,
            atol=ATOL
        )

        assert_close(
            results["loss_global"],
            manual_global,
            "Global loss"
        )

        assert_close(
            results["loss_balanced"],
            manual_balanced,
            "Balanced loss"
        )

        assert_close(
            results["mean_fg_loss"],
            manual_fg,
            "Foreground loss"
        )

        assert_close(
            results["mean_bg_loss"],
            manual_bg,
            "Background loss"
        )

        expected_loss = (
            manual_global
            if mode == "global"
            else manual_balanced
        )

        assert_close(
            results["loss_fb"],
            expected_loss,
            "Selected optimization loss"
        )

    print("Manual global loss:", manual_global.item())
    print("Manual balanced loss:", manual_balanced.item())
    print("PASS")


# ==========================================
# Test 3: Prototype repetition invariance
# ==========================================

def test_prototype_repetition():

    print("\n[Test 3] Prototype repetition invariance")

    (
        ir_features,
        fg_prototypes,
        bg_prototypes,
        mining_results
    ) = build_test_data()

    for mode in ["global", "balanced"]:

        discriminator = build_discriminator(mode)

        original = discriminator(
            ir_features,
            fg_prototypes,
            bg_prototypes,
            mining_results
        )

        repeated = discriminator(
            ir_features,
            fg_prototypes.repeat(3, 1),
            bg_prototypes,
            mining_results
        )

        assert torch.allclose(
            original["fg_probabilities"],
            repeated["fg_probabilities"],
            atol=ATOL
        )

        assert_close(
            original["loss_fb"],
            repeated["loss_fb"],
            "Prototype repetition loss"
        )

    print("PASS")


# ==========================================
# Test 4: Global vs Balanced
# ==========================================

def test_class_imbalance():

    print("\n[Test 4] Global vs Balanced")

    (
        ir_features,
        fg_prototypes,
        bg_prototypes,
        mining_results
    ) = build_test_data()

    # Reduce foreground weight to simulate
    # foreground-background imbalance.

    mining_results["fg_weights"] = (
        mining_results["fg_weights"]
        .detach() * 0.05
    )

    global_results = build_discriminator("global")(
        ir_features,
        fg_prototypes,
        bg_prototypes,
        mining_results
    )

    balanced_results = build_discriminator("balanced")(
        ir_features,
        fg_prototypes,
        bg_prototypes,
        mining_results
    )

    # Loss mode must not change semantic probabilities.

    assert torch.allclose(
        global_results["fg_probabilities"],
        balanced_results["fg_probabilities"],
        atol=ATOL
    )

    assert torch.allclose(
        global_results["bg_probabilities"],
        balanced_results["bg_probabilities"],
        atol=ATOL
    )

    assert_close(
        global_results["loss_global"],
        balanced_results["loss_global"],
        "Global reference loss"
    )

    assert_close(
        global_results["loss_balanced"],
        balanced_results["loss_balanced"],
        "Balanced reference loss"
    )

    assert_close(
        balanced_results["fg_loss_contribution"],
        balanced_results["mean_fg_loss"] / 2.0,
        "Balanced FG contribution"
    )

    assert_close(
        balanced_results["bg_loss_contribution"],
        balanced_results["mean_bg_loss"] / 2.0,
        "Balanced BG contribution"
    )

    shares = {}

    for mode, results in [
        ("global", global_results),
        ("balanced", balanced_results)
    ]:

        fg_contribution = results[
            "fg_loss_contribution"
        ]

        bg_contribution = results[
            "bg_loss_contribution"
        ]

        total_contribution = (
            fg_contribution + bg_contribution
        )

        assert_close(
            total_contribution,
            results["loss_fb"],
            f"{mode} total contribution"
        )

        assert total_contribution > 0

        fg_share = (
            fg_contribution / total_contribution
        )

        bg_share = (
            bg_contribution / total_contribution
        )

        shares[mode] = fg_share

        print(f"\nMode: {mode}")
        print("Loss:", results["loss_fb"].item())
        print("FG weight:", results["fg_weight_sum"])
        print("BG weight:", results["bg_weight_sum"])
        print(f"FG loss share: {fg_share:.2%}")
        print(f"BG loss share: {bg_share:.2%}")

    assert shares["balanced"] > shares["global"]

    print("PASS")


# ==========================================
# Test 5: Gradient propagation
# ==========================================

def test_gradient_propagation():

    print("\n[Test 5] Gradient propagation")

    for mode in ["global", "balanced"]:

        (
            ir_features,
            fg_prototypes,
            bg_prototypes,
            mining_results
        ) = build_test_data()

        discriminator = build_discriminator(mode)

        results = discriminator(
            ir_features,
            fg_prototypes,
            bg_prototypes,
            mining_results
        )

        results["loss_fb"].backward()

        assert ir_features.grad is not None

        assert torch.isfinite(
            ir_features.grad
        ).all().item()

        gradients = ir_features.grad.permute(
            0, 2, 3, 1
        )

        fg_gradients = gradients[
            mining_results["fg_mask"]
        ]

        bg_gradients = gradients[
            mining_results["bg_mask"]
        ]

        uncertain_gradients = gradients[
            mining_results["uncertain_mask"]
        ]

        assert fg_gradients.norm().item() > 0
        assert bg_gradients.norm().item() > 0

        assert torch.count_nonzero(
            uncertain_gradients
        ).item() == 0

        # Fixed RGB prototypes must not receive gradients.

        assert fg_prototypes.grad is None
        assert bg_prototypes.grad is None

        # Confidence weights must be detached.

        assert mining_results["fg_weights"].grad is None
        assert mining_results["bg_weights"].grad is None

        print(f"\nMode: {mode}")
        print(
            "FG gradient norm:",
            fg_gradients.norm().item()
        )
        print(
            "BG gradient norm:",
            bg_gradients.norm().item()
        )
        print(
            "Uncertain gradient norm:",
            uncertain_gradients.norm().item()
        )

    print("PASS")


# ==========================================
# Test 6: Uncertain region exclusion
# ==========================================

def test_uncertain_exclusion():

    print("\n[Test 6] Uncertain region exclusion")

    (
        ir_features,
        fg_prototypes,
        bg_prototypes,
        mining_results
    ) = build_test_data()

    modified_features = (
        ir_features.detach()
        .permute(0, 2, 3, 1)
        .clone()
    )

    uncertain_mask = mining_results[
        "uncertain_mask"
    ]

    modified_features[uncertain_mask] = (
        torch.randn_like(
            modified_features[uncertain_mask]
        ) * 100.0
    )

    modified_features = (
        modified_features
        .permute(0, 3, 1, 2)
        .contiguous()
        .requires_grad_(True)
    )

    for mode in ["global", "balanced"]:

        discriminator = build_discriminator(mode)

        original = discriminator(
            ir_features,
            fg_prototypes,
            bg_prototypes,
            mining_results
        )

        modified = discriminator(
            modified_features,
            fg_prototypes,
            bg_prototypes,
            mining_results
        )

        assert_close(
            original["loss_fb"],
            modified["loss_fb"],
            "Uncertain region exclusion"
        )

    print("PASS")


# ==========================================
# Test 7: Empty reliable regions
# ==========================================

def test_empty_regions():

    print("\n[Test 7] Empty reliable regions")

    for mode in ["global", "balanced"]:

        (
            ir_features,
            fg_prototypes,
            bg_prototypes,
            mining_results
        ) = build_test_data()

        mining_results["fg_mask"] = torch.zeros_like(
            mining_results["fg_mask"]
        )

        mining_results["bg_mask"] = torch.zeros_like(
            mining_results["bg_mask"]
        )

        mining_results["uncertain_mask"] = ~(
            mining_results["fg_mask"]
            | mining_results["bg_mask"]
        )

        mining_results["fg_weights"] = torch.zeros_like(
            mining_results["fg_weights"]
        )

        mining_results["bg_weights"] = torch.zeros_like(
            mining_results["bg_weights"]
        )

        results = build_discriminator(mode)(
            ir_features,
            fg_prototypes,
            bg_prototypes,
            mining_results
        )

        loss = results["loss_fb"]

        assert_close(loss, 0.0, "Empty loss")

        assert loss.requires_grad

        assert results["num_fg_tokens"] == 0
        assert results["num_bg_tokens"] == 0
        assert results["num_reliable_tokens"] == 0

        assert results["fg_probabilities"].numel() == 0
        assert results["bg_probabilities"].numel() == 0

        loss.backward()

        assert ir_features.grad is not None

        assert torch.count_nonzero(
            ir_features.grad
        ).item() == 0

        print(f"{mode}: empty region passed")

    print("PASS")


# ==========================================
# Test 8: Foreground-only and background-only
# ==========================================

def test_single_class_regions():

    print("\n[Test 8] Single-class regions")

    for mode in ["global", "balanced"]:

        for active_class in ["fg", "bg"]:

            (
                ir_features,
                fg_prototypes,
                bg_prototypes,
                mining_results
            ) = build_test_data()

            inactive_class = (
                "bg" if active_class == "fg" else "fg"
            )

            mask_key = f"{inactive_class}_mask"
            weight_key = f"{inactive_class}_weights"

            mining_results[mask_key] = torch.zeros_like(
                mining_results[mask_key]
            )

            mining_results[weight_key] = torch.zeros_like(
                mining_results[weight_key]
            )

            mining_results["uncertain_mask"] = ~(
                mining_results["fg_mask"]
                | mining_results["bg_mask"]
            )

            results = build_discriminator(mode)(
                ir_features,
                fg_prototypes,
                bg_prototypes,
                mining_results
            )

            loss = results["loss_fb"]

            assert torch.isfinite(loss).item()
            assert loss.requires_grad
            assert loss.item() > 0

            assert results[
                f"num_{inactive_class}_tokens"
            ] == 0

            assert_close(
                results["loss_global"],
                results["loss_balanced"],
                "Single-class loss"
            )

            assert_close(
                loss,
                results[f"mean_{active_class}_loss"],
                "Active class loss"
            )

            assert_close(
                results[
                    f"{inactive_class}_loss_contribution"
                ],
                0.0,
                "Inactive class contribution"
            )

            loss.backward()

            assert ir_features.grad is not None

            assert torch.isfinite(
                ir_features.grad
            ).all().item()

            assert ir_features.grad.norm().item() > 0

            print(
                f"{mode} / {active_class}-only: "
                f"loss={loss.item():.6f}"
            )

    print("PASS")


# ==========================================
# Test 9: Zero confidence weights
# ==========================================

def test_zero_weights():

    print("\n[Test 9] Zero confidence weights")

    for mode in ["global", "balanced"]:

        (
            ir_features,
            fg_prototypes,
            bg_prototypes,
            mining_results
        ) = build_test_data()

        # Reliable masks remain unchanged,
        # but confidence weights are zero.

        mining_results["fg_weights"] = torch.zeros_like(
            mining_results["fg_weights"]
        )

        mining_results["bg_weights"] = torch.zeros_like(
            mining_results["bg_weights"]
        )

        results = build_discriminator(mode)(
            ir_features,
            fg_prototypes,
            bg_prototypes,
            mining_results
        )

        assert results["num_reliable_tokens"] == 6

        assert_close(
            results["weight_sum"],
            0.0,
            "Weight sum"
        )

        assert_close(
            results["loss_fb"],
            0.0,
            "Zero-weight loss"
        )

        assert results["loss_fb"].requires_grad

        results["loss_fb"].backward()

        assert ir_features.grad is not None

        assert torch.count_nonzero(
            ir_features.grad
        ).item() == 0

        print(f"{mode}: zero weights passed")

    print("PASS")


# ==========================================
# Test 10: Actual feature optimization
# ==========================================

def test_feature_optimization():

    print("\n[Test 10] Actual feature optimization")

    for mode in ["global", "balanced"]:

        (
            ir_features,
            fg_prototypes,
            bg_prototypes,
            mining_results
        ) = build_test_data()

        fg_prototypes = fg_prototypes.detach()
        bg_prototypes = bg_prototypes.detach()

        discriminator = build_discriminator(mode)

        trainable_features = torch.nn.Parameter(
            ir_features.detach().clone()
        )

        optimizer = torch.optim.SGD(
            [trainable_features],
            lr=0.1
        )

        initial_features = (
            trainable_features.detach().clone()
        )

        with torch.no_grad():

            initial = discriminator(
                trainable_features,
                fg_prototypes,
                bg_prototypes,
                mining_results
            )

        initial_loss = initial["loss_fb"].item()

        initial_fg_probability = initial[
            "mean_fg_probability"
        ]

        initial_bg_probability = initial[
            "mean_bg_probability"
        ]

        for step in range(50):

            optimizer.zero_grad(set_to_none=True)

            results = discriminator(
                trainable_features,
                fg_prototypes,
                bg_prototypes,
                mining_results
            )

            loss = results["loss_fb"]

            assert torch.isfinite(loss).item()

            loss.backward()

            optimizer.step()

        with torch.no_grad():

            final = discriminator(
                trainable_features,
                fg_prototypes,
                bg_prototypes,
                mining_results
            )

        final_loss = final["loss_fb"].item()

        final_fg_probability = final[
            "mean_fg_probability"
        ]

        final_bg_probability = final[
            "mean_bg_probability"
        ]

        assert final_loss < initial_loss

        assert (
            final_fg_probability
            > initial_fg_probability
        )

        assert (
            final_bg_probability
            > initial_bg_probability
        )

        uncertain_mask = mining_results[
            "uncertain_mask"
        ]

        initial_uncertain = (
            initial_features.permute(0, 2, 3, 1)
            [uncertain_mask]
        )

        final_uncertain = (
            trainable_features.detach()
            .permute(0, 2, 3, 1)
            [uncertain_mask]
        )

        assert torch.equal(
            initial_uncertain,
            final_uncertain
        )

        print(f"\nMode: {mode}")

        print(
            f"Loss: {initial_loss:.6f} "
            f"-> {final_loss:.6f}"
        )

        print(
            f"FG probability: "
            f"{initial_fg_probability:.6f} "
            f"-> {final_fg_probability:.6f}"
        )

        print(
            f"BG probability: "
            f"{initial_bg_probability:.6f} "
            f"-> {final_bg_probability:.6f}"
        )

    print("PASS")


# ==========================================
# Test 11: Invalid overlapping masks
# ==========================================

def test_overlapping_masks():

    print("\n[Test 11] Invalid overlapping masks")

    (
        ir_features,
        fg_prototypes,
        bg_prototypes,
        mining_results
    ) = build_test_data()

    mining_results["bg_mask"] = (
        mining_results["bg_mask"]
        | mining_results["fg_mask"]
    )

    mining_results["uncertain_mask"] = ~(
        mining_results["fg_mask"]
        | mining_results["bg_mask"]
    )

    discriminator = build_discriminator("global")

    try:

        discriminator(
            ir_features,
            fg_prototypes,
            bg_prototypes,
            mining_results
        )

    except (ValueError, RuntimeError, AssertionError):

        print("Overlapping masks correctly rejected.")

    else:

        raise AssertionError(
            "Overlapping masks were not rejected."
        )

    print("PASS")


# ==========================================
# Test 12: Invalid loss mode
# ==========================================

def test_invalid_loss_mode():

    print("\n[Test 12] Invalid loss mode")

    try:

        build_discriminator("invalid_mode")

    except ValueError:

        print("Invalid loss mode correctly rejected.")

    else:

        raise AssertionError(
            "Invalid loss mode was not rejected."
        )

    print("PASS")


# ==========================================
# Main
# ==========================================

def main():

    print("=" * 70)
    print("FGSD UNIT TEST")
    print("=" * 70)

    print("Device:", DEVICE)
    print("Temperature:", TEMPERATURE)
    print("Loss modes: global, balanced")

    tests = [
        test_basic_forward,
        test_manual_calculation,
        test_prototype_repetition,
        test_class_imbalance,
        test_gradient_propagation,
        test_uncertain_exclusion,
        test_empty_regions,
        test_single_class_regions,
        test_zero_weights,
        test_feature_optimization,
        test_overlapping_masks,
        test_invalid_loss_mode,
    ]

    passed = 0

    for test in tests:

        test()

        passed += 1

    print("\n" + "=" * 70)
    print("FGSD TEST SUMMARY")
    print("=" * 70)

    print(f"Passed: {passed}/{len(tests)}")
    print("Global mode: PASSED")
    print("Balanced mode: PASSED")

    print("\nAll FGSD tests passed successfully!")

    print("=" * 70)


if __name__ == "__main__":

    main()