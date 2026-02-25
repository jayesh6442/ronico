import math


def main():
    try:
        num = int(input("Enter a number to compute its factorial: "))
        if num < 0:
            print("Factorial is not defined for negative numbers.")
        else:
            result = math.factorial(num)
            print(f"The factorial of {num} is {result}.")
    except ValueError:
        print("Please enter a valid integer.")


if __name__ == "__main__":
    main()
