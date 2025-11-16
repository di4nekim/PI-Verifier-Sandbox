"""
Student: Ivy Rodriguez
Student ID: student_009

CS 101 - Assignment 3: String Manipulation Functions
"""

def is_palindrome(s: str) -> bool:
    """
    Checks if a string is a palindrome.
    Handles case, spaces, and punctuation.
    """
    cleaned = ''.join(c.lower() for c in s if c.isalnum())
    return cleaned == cleaned[::-1]


def count_vowels(s: str) -> int:
    """
    Counts vowels in a string (case insensitive).
    """
    vowels = 'aeiouAEIOU'
    return sum(c in vowels for c in s)


def reverse_words(s: str) -> str:
    """
    Reverses the order of words.
    """
    return ' '.join(reversed(s.split()))
