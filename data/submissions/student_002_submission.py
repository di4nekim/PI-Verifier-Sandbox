"""
Student: Bob Martinez
Student ID: student_002
"""

def is_palindrome(s: str) -> bool:
    """Check if string is palindrome"""
    # Convert to lowercase and remove spaces
    s = s.lower().replace(' ', '')
    return s == s[::-1]


def count_vowels(s: str) -> int:
    """Count vowels in string"""
    count = 0
    for char in s.lower():
        if char in 'aeiou':
            count += 1
    return count


def reverse_words(s: str) -> str:
    """Reverse word order"""
    return ' '.join(s.split()[::-1])
