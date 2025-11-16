"""
Student: Alice Chen
Student ID: student_001

CS 101 - Assignment 3: String Manipulation Functions
"""

def is_palindrome(s: str) -> bool:
    """
    Check if a string is a palindrome.

    Args:
        s: Input string to check

    Returns:
        True if string is a palindrome, False otherwise
    """
    # Remove spaces and punctuation, convert to lowercase
    cleaned = ''.join(c.lower() for c in s if c.isalnum())
    return cleaned == cleaned[::-1]


def count_vowels(s: str) -> int:
    """
    Count the number of vowels in a string.

    Args:
        s: Input string

    Returns:
        Number of vowels found
    """
    vowels = 'aeiouAEIOU'
    return sum(1 for c in s if c in vowels)


def reverse_words(s: str) -> str:
    """
    Reverse the order of words in a string.

    Args:
        s: Input string

    Returns:
        String with words in reversed order
    """
    words = s.split()
    return ' '.join(reversed(words))
