from predictor import predict_clause

def main():
    print("\nClause Classification Test")
    print("--------------------------")

    text = input("Enter clause text:\n\n> ")

    result = predict_clause(text)

    print("\nResult:")
    print(result)

if __name__ == "__main__":
    main()