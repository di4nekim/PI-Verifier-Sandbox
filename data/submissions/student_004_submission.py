"""
Student: David Kim
Student ID: student_004
"""

import re

def is_palindrome(s: str) -> bool:
    """
    Checks if a string is a palindrome, ignoring case and non-alphanumeric characters.
    """
    cleaned = re.sub(r'[^a-zA-Z0-9]', '', s).lower()
    return cleaned == cleaned[::-1]


def count_vowels(s: str) -> int:
    """
    Counts the number of vowels in a string.
    """
    return sum(1 for c in s.lower() if c in 'aeiou')


def reverse_words(s: str) -> str:
    """
    Reverses the order of words in a string.
    """
    return ' '.join(s.split()[::-1])
