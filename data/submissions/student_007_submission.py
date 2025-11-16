"""
Student: Grace Patel
Student ID: student_007

CS 101 - Assignment 3: String Manipulation Functions
"""

def is_palindrome(s: str) -> bool:
    """
    Check if a string is a palindrome.

    Args:
        s: Input string

    Returns:
        True if palindrome, False otherwise
    """
    import string
    cleaned = ''.join(c.lower() for c in s if c not in string.punctuation and c != ' ')
    return cleaned == cleaned[::-1]


def count_vowels(s: str) -> int:
    """
    Count vowels in string.

    Args:
        s: Input string

    Returns:
        Number of vowels
    """
    return sum(1 for char in s.lower() if char in 'aeiou')


def reverse_words(s: str) -> str:
    """
    Reverse word order.

    Args:
        s: Input string

    Returns:
        String with reversed word order
    """
    return ' '.join(s.split()[::-1])
