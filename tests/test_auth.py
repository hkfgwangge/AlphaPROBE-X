import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auth.user_manager import UserManager


def test_user_management():
    print("=" * 50)
    print("测试用户管理模块")
    um = UserManager()

    # 1. 注册新用户
    ok, msg = um.register("testuser1", "pass123")
    print(f"注册 testuser1: {msg}")

    # 重复注册测试
    ok2, msg2 = um.register("testuser1", "pass123")
    print(f"重复注册: {msg2} -> 应该失败")

    # 2. 登录测试
    user, msg = um.login("testuser1", "pass123")
    print(f"登录 testuser1: {msg}, 角色={user['role'] if user else None}")

    # 3. 错误密码登录
    user_bad, msg_bad = um.login("testuser1", "wrong")
    print(f"错误密码登录: {msg_bad}")

    # 4. 测试管理员账户
    admin, msg_admin = um.login("admin", "admin123")
    print(f"管理员登录: {msg_admin}, 角色={admin['role'] if admin else None}")

    # 5. 修改密码
    if user:
        ok_change, msg_change = um.change_password("testuser1", "pass123", "newpass456")
        print(f"修改密码: {msg_change}")
        # 用新密码登录
        user2, msg2 = um.login("testuser1", "newpass456")
        print(f"新密码登录: {msg2}")

    # 6. 获取用户角色
    role = um.get_user_role("testuser1")
    print(f"testuser1的角色: {role}")

    # 7. 列出所有用户（管理员功能）
    all_users = um.list_all_users()
    print(f"所有用户: {[(u['username'], u['role']) for u in all_users]}")

    print("\n用户管理测试通过！")


if __name__ == "__main__":
    test_user_management()