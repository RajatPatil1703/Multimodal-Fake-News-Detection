from english_classifier import EnglishNewsClassifier


def main():

    classifier = EnglishNewsClassifier()

    text = (
        "The government announced a new education policy "
        "to improve access to higher education."
    )

    result = classifier.predict(text)

    print("\nCLASSIFICATION RESULT")
    print("=" * 40)

    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()