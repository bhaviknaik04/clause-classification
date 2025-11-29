from predictor import predict_clause

def main():
    text = """
    Subject to Clauses 9.1 and 9.2, each party's total liability under or in
    connection with this Agreement is limited to the total fees paid in the
    previous year.
    """
    result = predict_clause(text)
    print(result)

if __name__ == "__main__":
    main()