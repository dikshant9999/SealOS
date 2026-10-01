"""Deterministic check of extracted-memory persistence, isolated from real profiles.

Under pytest the root conftest.py points SealOS at a temporary profile. When run directly as a
script it uses a throwaway temporary data directory, so it can never write to data/users/.
"""

from memory.manager import load_memory, save_extracted_memories


TEST_DATA = {
    "memories": [
        {"category": "preferences", "key": "hobby", "value": "chess"},
        {"category": "preferences", "key": "hobby", "value": "drawing"},
    ]
}


def test_extracted_hobbies_are_merged_in_isolated_profile(isolated_sealos):
    save_extracted_memories(TEST_DATA)
    save_extracted_memories(TEST_DATA)
    assert load_memory() == {"preferences": {"hobby": ["chess", "drawing"]}}
    assert (isolated_sealos / "memory.json").is_file()


if __name__ == "__main__":
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as data_dir:
        os.environ["SEALOS_DATA_DIR"] = data_dir
        os.environ["SEALOS_USER_ID"] = "manual-check"
        save_extracted_memories(TEST_DATA)
        print(load_memory())
