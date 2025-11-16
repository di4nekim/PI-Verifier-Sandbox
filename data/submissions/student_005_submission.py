"""
Student: Emma Wilson
Student ID: student_005

CS 101 - Assignment 3: String Manipulation Functions
"""

def is_palindrome(s: str) -> bool:
    """Check if string is palindrome"""
    # Bug: doesn't handle punctuation or spaces
    return s.lower() == s.lower()[::-1]


def count_vowels(s: str) -> int:
    """Count vowels"""
    vowels = 'aeiouAEIOU'
    count = 0
    for char in s:
        if char in vowels:
            count += 1
    return count


def reverse_words(s: str) -> str:
    """Reverse words"""
    return ' '.join(s.split()[::-1])
