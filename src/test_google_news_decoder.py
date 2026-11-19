from googlenewsdecoder import gnewsdecoder

# Replace this with the Google News RSS article URL
# from your previous Nature article test.
google_news_url = input("Paste Google News article URL: ").strip()

print("\nResolving Google News URL...\n")

try:
    result = gnewsdecoder(google_news_url, interval=1)

    print("Decoder result:")
    print(result)

    if isinstance(result, dict) and result.get("decoded_url"):
        print("\nOriginal publisher URL:")
        print(result["decoded_url"])
    else:
        print("\nOriginal publisher URL could not be resolved.")

except Exception as error:
    print(f"Error: {error}")