"""
Student: Frank Lee
Student ID: student_006

CS 101 - Assignment 3: String Manipulation Functions
"""

def is_palindrome(s: str) -> bool:
    # Missing docstring
    cleaned = ''
    for c in s:
        if c.isalnum():
            cleaned += c.lower()
    return cleaned == cleaned[::-1]


def count_vowels(s: str) -> int:
    # Missing docstring
    return sum(1 for c in s.lower() if c in 'aeiou')


def reverse_words(s: str) -> str:
    # Missing docstring
    words = s.split()
    words.reverse()
    return ' '.join(words)
