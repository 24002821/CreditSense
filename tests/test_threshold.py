# Classification threshold boundary test

threshold = 0.35

# Define probabilities and expected classifications
test_cases = [
    (0.3499, 0),
    (0.3500, 1),
    (0.3501, 1)
]

# Test each probability against classification threshold
for default_probability, expected_class in test_cases:

    # Use the existing classification logic
    predicted_class = int(default_probability >= threshold)

    # Convert the predicted class into a readable classification
    classification = (
        "Higher risk of default"
        if predicted_class == 1
        else "Lower risk of default"
    )

    # Verify that the classification matches the expected result
    assert predicted_class == expected_class, "Classification test failed"

    print(f"Default probability: {default_probability:.2%}")
    print(f"Classification: {classification}")
    print("Test result: PAssed\n")
