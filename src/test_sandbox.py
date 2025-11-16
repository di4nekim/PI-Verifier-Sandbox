"""Test script for sandbox abstraction layer."""

import asyncio
import sys
from sandbox import create_sandbox_provider


async def test_sandbox_provider(provider_type: str):
    """Test basic sandbox operations."""
    print(f"\n{'='*60}")
    print(f"Testing {provider_type.upper()} sandbox provider")
    print(f"{'='*60}\n")

    try:
        # Create provider
        print(f"1. Creating {provider_type} provider...")
        provider = create_sandbox_provider(provider_type=provider_type)
        print(f"   ✓ Provider created: {provider.__class__.__name__}")

        # Create sandbox
        print("\n2. Creating sandbox...")
        sandbox_id = await provider.create()
        print(f"   ✓ Sandbox created: {sandbox_id}")

        # Test command execution
        print("\n3. Testing command execution...")
        result = await provider.execute(sandbox_id, "echo 'Hello from sandbox!'")
        print(f"   ✓ Command output: {result.strip()}")

        # Test Python execution
        print("\n4. Testing Python execution...")
        result = await provider.execute(
            sandbox_id,
            "python3 -c \"print('Python version:', __import__('sys').version.split()[0])\""
        )
        print(f"   ✓ {result.strip()}")

        # Test file writing
        print("\n5. Testing file write...")
        test_content = "Hello, this is a test file!\nLine 2\nLine 3"
        await provider.write_file(sandbox_id, "/tmp/test.txt", test_content)
        print(f"   ✓ File written to /tmp/test.txt")

        # Test file reading
        print("\n6. Testing file read...")
        read_content = await provider.read_file(sandbox_id, "/tmp/test.txt")
        print(f"   ✓ File read successfully")
        print(f"   Content:\n{read_content}")

        # Verify content matches
        if read_content.strip() == test_content.strip():
            print(f"   ✓ Content verification PASSED")
        else:
            print(f"   ✗ Content verification FAILED")
            return False

        # Test file operations with code
        print("\n7. Testing Python script execution...")
        script = """
import json

data = {
    "message": "Sandbox is working!",
    "test": "passed",
    "items": [1, 2, 3, 4, 5]
}

print(json.dumps(data, indent=2))
"""
        await provider.write_file(sandbox_id, "/tmp/script.py", script)
        result = await provider.execute(sandbox_id, "python3 /tmp/script.py")
        print(f"   ✓ Script output:\n{result}")

        # Cleanup
        print("\n8. Cleaning up sandbox...")
        await provider.cleanup(sandbox_id)
        print(f"   ✓ Sandbox cleaned up")

        print(f"\n{'='*60}")
        print(f"✓ ALL TESTS PASSED for {provider_type.upper()} provider")
        print(f"{'='*60}\n")
        return True

    except Exception as e:
        print(f"\n{'='*60}")
        print(f"✗ TEST FAILED for {provider_type.upper()} provider")
        print(f"Error: {e}")
        print(f"{'='*60}\n")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Run tests for available providers."""
    import os

    # Check which provider to test
    provider = os.getenv("SANDBOX_PROVIDER", "local")

    print("\n" + "="*60)
    print("SANDBOX ABSTRACTION LAYER TEST")
    print("="*60)
    print(f"\nProvider selected: {provider}")
    print(f"(Set SANDBOX_PROVIDER=prime or SANDBOX_PROVIDER=local to change)\n")

    if provider == "local":
        print("Testing LOCAL DOCKER provider...")
        print("Prerequisites:")
        print("  - Docker must be installed and running")
        print("  - 'docker' Python package must be installed")
        print("")

    elif provider == "prime":
        print("Testing PRIME INTELLECT provider...")
        print("Prerequisites:")
        print("  - 'prime-sandboxes' Python package must be installed")
        print("  - Prime Intellect authentication configured")
        print("")

    # Run test
    success = await test_sandbox_provider(provider)

    if success:
        print("\n🎉 Sandbox abstraction layer is working correctly!")
        return 0
    else:
        print("\n❌ Sandbox abstraction layer test failed!")
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
