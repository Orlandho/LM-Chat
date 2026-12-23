# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of LM-Chat. They run in Kit through omni.kit.test, not in pytest.

omni.kit.test imports this package because ``config/extension.toml`` lists the python
module ``orlandodorival.lm_chat.kit``. ``scan_for_test_modules`` then makes it import
every ``test*.py`` file here, so the smoke tests and the Kit tests of the other pieces
run in the same process. This file imports nothing, so the package stays importable
without Kit. Run them with ``scripts/run_kit_tests.ps1``.
"""

scan_for_test_modules = True
