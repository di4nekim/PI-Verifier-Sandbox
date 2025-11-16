"""
Student: Carol Johnson
Student ID: student_003
"""

def is_palindrome(s: str) -> bool:
    """Check if palindrome"""
    s = s.lower()
    return s == s[::-1]


def count_vowels(s: str) -> int:
    """Count vowels"""
    vowels = ['a', 'e', 'i', 'o', 'u']
    count = 0
    for letter in s:
        if letter.lower() in vowels:
            count += 1
    return count


def reverse_words(s: str) -> str:
    """Reverse words in string"""
    word_list = s.split(' ')
    word_list.reverse()
    return ' '.join(word_list)
