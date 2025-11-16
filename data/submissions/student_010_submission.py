"""
Student: Jack Thompson
Student ID: student_010

CS 101 - Assignment 3: String Manipulation Functions
"""

def is_palindrome(s):
    # Missing type hints
    # Missing docstring
    return s.lower() == s.lower()[::-1]


def count_vowels(s):
    # Missing type hints
    # Missing docstring
    count = 0
    for c in s:
        if c == 'a' or c == 'e' or c == 'i' or c == 'o' or c == 'u':
            count += 1
        elif c == 'A' or c == 'E' or c == 'I' or c == 'O' or c == 'U':
            count += 1
    return count


def reverse_words(s):
    # Missing type hints
    # Missing docstring
    # Bug: doesn't handle multiple spaces well
    words_list = s.split()
    reversed_list = []
    for word in words_list:
        reversed_list.insert(0, word)
    final = ''
    for i in range(len(reversed_list)):
        final += reversed_list[i]
        if i < len(reversed_list) - 1:
            final += ' '
    return final
