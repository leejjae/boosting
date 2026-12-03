"""Read-only browser login check for one site of one container set (BrowserGym's ui_login, as the tasks use it).

  python experiments/webarena_sd/check_login.py shopping_admin --set b
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CHROME151, SITES, load_env  # noqa: E402

ENDPOINT = {'shopping': '/customer/account/', 'shopping_admin': '/admin/dashboard/', 'gitlab': '/-/profile', 'reddit': '/'}  # admin base is .../admin
LOGIN_MARK = {'shopping': '/customer/account/login', 'shopping_admin': '/admin/admin/', 'gitlab': '/users/sign_in', 'reddit': '/login'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('site', choices=SITES)
    p.add_argument('--set', dest='site_set', default='a', choices=('a', 'b', 'c'))
    args = p.parse_args()
    load_env(8000, args.site_set)
    from browsergym.webarena.instance import WebArenaInstance
    from playwright.sync_api import sync_playwright
    instance = WebArenaInstance()
    kwargs = {'headless': True}
    if CHROME151.is_file():
        kwargs['executable_path'] = str(CHROME151)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(**kwargs)
        try:
            context = browser.new_context()
            context.set_default_timeout(45000)
            page = context.new_page()
            instance.ui_login(args.site, page)
            url = instance.urls[args.site] + ENDPOINT[args.site]
            response = page.goto(url, wait_until='domcontentloaded')
            if response is None or response.status != 200:
                raise RuntimeError(f'authenticated page HTTP check failed: {url}')
            if args.site == 'reddit':
                page.locator('form[action^="/log_out"] button').wait_for(state='attached')
            elif args.site == 'shopping_admin':
                if 'dashboard' not in page.url:
                    raise RuntimeError(f'shopping_admin login did not reach the dashboard: {page.url}')
            elif LOGIN_MARK[args.site] in page.url:
                raise RuntimeError(f'{args.site} login did not establish a session: {page.url}')
            print(json.dumps(dict(site=args.site, set=args.site_set, browser_login_verified=True, url=page.url)))
        finally:
            browser.close()


if __name__ == '__main__':
    main()
