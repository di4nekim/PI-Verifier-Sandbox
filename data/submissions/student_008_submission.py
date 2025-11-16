"""
Student: Henry Zhang
Student ID: student_008

CS 101 - Assignment 3: String Manipulation Functions
"""

def is_palindrome(s: str) -> bool:
    """Check if palindrome"""
    s = s.lower()
    s = s.replace(' ', '')
    # Bug: only removes spaces, not punctuation
    return s == s[::-1]


def count_vowels(s: str) -> int:
    """Count vowels"""
    vowel_list = ['a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U']
    total = 0
    for letter in s:
        if letter in vowel_list:
            total = total + 1
    return total


def reverse_words(s: str) -> str:
    """Reverse words"""
    # Inefficient but works
    result = ""
    words = s.split(' ')
    for i in range(len(words) - 1, -1, -1):
        result += words[i]
        if i > 0:
            result += ' '
    return result
