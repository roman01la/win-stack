/*
 * SPDX-License-Identifier: MIT
 * Verifies that an Authenticode-signed PE passes the exact CryptQueryObject +
 * WinVerifyTrust + CertGetNameStringA("NVIDIA ") sequence used by Streamline NGX.
 */
#include <windows.h>
#include <wincrypt.h>
#include <wintrust.h>
#include <softpub.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv)
{
    const char *path_a = (argc > 1) ? argv[1] : "C:\\ProgramData\\NVIDIA\\NGX\\_nvngx.dll";
    wchar_t path_w[MAX_PATH];
    if (MultiByteToWideChar(CP_UTF8, 0, path_a, -1, path_w, MAX_PATH) <= 0) {
        fprintf(stderr, "FAIL: invalid path\n");
        return 1;
    }

    HCERTSTORE store = NULL;
    HCRYPTMSG msg = NULL;
    DWORD enc = 0, ctype = 0, ftype = 0;
    BOOL qok = CryptQueryObject(
        CERT_QUERY_OBJECT_FILE, path_w,
        CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED,
        CERT_QUERY_FORMAT_FLAG_BINARY,
        0, &enc, &ctype, &ftype, &store, &msg, NULL);
    if (!qok) {
        fprintf(stderr, "FAIL: CryptQueryObject err=0x%08lx (%s)\n",
                (unsigned long)GetLastError(), path_a);
        return 2;
    }

    GUID action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    WINTRUST_FILE_INFO fi;
    memset(&fi, 0, sizeof(fi));
    fi.cbStruct = sizeof(fi);
    fi.pcwszFilePath = path_w;

    WINTRUST_DATA wtd;
    memset(&wtd, 0, sizeof(wtd));
    wtd.cbStruct = sizeof(wtd);
    wtd.dwUIChoice = WTD_UI_NONE;
    wtd.fdwRevocationChecks = WTD_REVOKE_NONE;
    wtd.dwUnionChoice = WTD_CHOICE_FILE;
    wtd.pFile = &fi;
    wtd.dwStateAction = WTD_STATEACTION_VERIFY;
    wtd.dwProvFlags = WTD_SAFER_FLAG;

    LONG lStatus = WinVerifyTrust(NULL, &action, &wtd);
    printf("WinVerifyTrust=0x%08lx\n", (unsigned long)lStatus);

    int ok = 0;
    if (lStatus == 0) {
        CRYPT_PROVIDER_DATA *pdata = WTHelperProvDataFromStateData(wtd.hWVTStateData);
        CRYPT_PROVIDER_SGNR *sgnr = pdata ? WTHelperGetProvSignerFromChain(pdata, 0, FALSE, 0) : NULL;
        CRYPT_PROVIDER_CERT *pcert = sgnr ? WTHelperGetProvCertFromChain(sgnr, 0) : NULL;
        if (pcert && pcert->pCert) {
            char name[256] = {0};
            CertGetNameStringA(pcert->pCert, CERT_NAME_SIMPLE_DISPLAY_TYPE, 0, NULL, name, sizeof(name));
            printf("Signer=\"%s\"\n", name);
            if (strncmp(name, "NVIDIA ", 7) == 0)
                ok = 1;
        }
    }

    wtd.dwStateAction = WTD_STATEACTION_CLOSE;
    WinVerifyTrust(NULL, &action, &wtd);
    if (msg) CryptMsgClose(msg);
    if (store) CertCloseStore(store, 0);

    printf("TEST_WINTRUST_PE=%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 3;
}
